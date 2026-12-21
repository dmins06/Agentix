#!/usr/bin/env python3
"""Validate Agentix's static scaffold with the Python standard library.

This checks repository conventions, not arbitrary Markdown/YAML/Mermaid and
not project-map freshness. See docs/guides/validation.md for the boundary.
"""

import argparse
import json
import os
import re
from datetime import date
from pathlib import Path
from urllib.parse import unquote, urlsplit


DOMAINS = (
    'architecture programming data-engineering ai-ml database frontend '
    'backend devops security testing troubleshooting'
).split()
MAP_FILES = (
    'INDEX.md PROJECT_CONTEXT.md ARCHITECTURE.mmd FILE_MAP.json STATE.json '
    'DECISIONS.md HANDOFF.md'
).split()
SKILLS = ('diminn-workflow', 'agentix-knowledge', 'agentix-flowmap')
REQUIRED_FILES = [
    'README.md', 'AI_USAGE.md', 'CONTRIBUTING.md', 'CHANGELOG.md', '.gitignore',
    'docs/architecture/overview.md', 'docs/architecture/agentix.mmd',
    'docs/architecture/lifecycle.md', 'docs/architecture/workflow-import.md',
    'docs/guides/installation.md', 'docs/guides/usage.md',
    'docs/guides/validation.md', 'docs/roadmap.md',
    'skills/agentix-knowledge/INDEX.md',
    'skills/agentix-knowledge/references/README.md',
    'skills/agentix-flowmap/references/map-contract.md',
    'scripts/validate_scaffold.py', 'tests/integration/test_scaffold.py',
    '.agentix/flows/session-lifecycle.mmd',
] + [f'skills/{name}/SKILL.md' for name in SKILLS] + [
    f'{folder}/{name}'
    for folder in ('.agentix', 'skills/agentix-flowmap/templates')
    for name in MAP_FILES
]
REQUIRED_DIRS = [
    'skills/agentix-knowledge/scripts', 'skills/agentix-flowmap/scripts',
    'skills/agentix-flowmap/templates/flows',
    'tests/knowledge', 'tests/flowmap', 'tests/integration',
] + [f'skills/agentix-knowledge/references/{domain}' for domain in DOMAINS]
SKIP_DIRS = {'.git', '.venv', '.venv-ml', '__pycache__', '.pytest_cache', 'node_modules'}


def source_files(root):
    for folder, directories, filenames in os.walk(root):
        directories[:] = sorted(d for d in directories if d not in SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(folder) / name


def outside_code(text):
    """Remove fenced blocks and inline code from the supported Markdown."""
    lines = []
    fence = None
    for line in text.splitlines():
        match = re.match(r'^\s*(`{3,}|~{3,})(.*)$', line)
        if match:
            marker, suffix = match.groups()
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not suffix.strip():
                fence = None
            continue
        if fence is None:
            lines.append(re.sub(r'`[^`]*`', '', line))
    return '\n'.join(lines)


def heading_ids(text):
    counts = {}
    anchors = set()
    for heading in re.findall(r'^#{1,6}\s+(.+?)\s*#*$', outside_code(text), re.M):
        slug = re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')
        count = counts.get(slug, 0)
        anchors.add(f'{slug}-{count}' if count else slug)
        counts[slug] = count + 1
    return anchors


def link_errors(path, root, text):
    errors = []
    for target in re.findall(r'!?\[[^\]\n]*\]\(([^)\n]+)\)', outside_code(text)):
        target = target.strip().strip('<>')
        parsed = urlsplit(target)
        if parsed.scheme in {'http', 'https', 'mailto'}:
            continue
        if parsed.scheme or parsed.netloc:
            errors.append(f'unsupported link: {target}')
            continue
        destination = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
        if not destination.is_relative_to(root) or not destination.exists():
            errors.append(f'broken or external local link: {target}')
        elif parsed.fragment and destination.suffix == '.md':
            if unquote(parsed.fragment) not in heading_ids(destination.read_text(encoding='utf-8')):
                errors.append(f'missing heading anchor: {target}')
    return errors


def metadata_errors(path, text):
    """Require this repository's deliberately small plain-scalar YAML subset."""
    match = re.match(r'\A---\n(.*?)\n---\n', text, re.S)
    if not match:
        return ['missing or malformed YAML frontmatter']
    fields = {}
    for line in match.group(1).splitlines():
        item = re.fullmatch(r'(name|description): ([A-Za-z0-9][^\n]*)', line)
        if not item or item[1] in fields or ': ' in item[2] or ' #' in item[2]:
            return ['frontmatter must contain unique name/description plain string fields']
        fields[item[1]] = item[2]
    name = fields.get('name', '')
    if name != path.parent.name or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name) or len(name) > 64:
        return ['skill name must match its directory and use lowercase hyphenated words']
    description = fields.get('description', '')
    if not 1 <= len(description) <= 1024 or any(c in description for c in '<>'):
        return ['skill description must be a nonempty plain string of at most 1024 characters']
    return []


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f'nonstandard JSON value: {value}')


def string_list(value):
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def mapped_file(root, value):
    return (
        isinstance(value, str) and bool(value) and '\\' not in value
        and not Path(value).is_absolute() and '..' not in Path(value).parts
        and (root / value).resolve().is_relative_to(root)
        and (root / value).is_file()
    )


def map_errors(data, root, template):
    if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        return ['file map must be an object with schema_version 1']
    if data.get('project') != (None if template else 'Agentix'):
        return ['unexpected file-map project identity']
    modules, flows = data.get('modules'), data.get('flows')
    if not isinstance(modules, list) or not isinstance(flows, list):
        return ['file map modules and flows must be lists']
    if template:
        return [] if not modules and not flows else ['uninitialized template must have empty mappings']
    if not modules or not flows:
        return ['Agentix file map must contain modules and flows']
    ids = []
    errors = []
    for module in modules:
        if not isinstance(module, dict) or not isinstance(module.get('id'), str) or not module['id']:
            return ['each module needs a nonempty string id']
        ids.append(module['id'])
        if not isinstance(module.get('summary'), str) or not module['summary']:
            errors.append(f'{module["id"]}: missing summary')
        paths = module.get('paths')
        if not string_list(paths) or not paths or not all(mapped_file(root, p) for p in paths):
            errors.append(f'{module["id"]}: missing or unsafe mapped file')
    if len(ids) != len(set(ids)):
        errors.append('duplicate module ids')
    for module in modules:
        deps = module.get('depends_on')
        if not string_list(deps) or any(d not in ids or d == module['id'] for d in deps):
            errors.append(f'{module["id"]}: invalid module dependencies')
    flow_ids = []
    for flow in flows:
        if not isinstance(flow, dict) or not isinstance(flow.get('id'), str) or not flow['id']:
            errors.append('each flow needs a nonempty string id')
            continue
        flow_ids.append(flow['id'])
        if not mapped_file(root, flow.get('path')) or not flow['path'].endswith('.mmd'):
            errors.append(f'{flow["id"]}: invalid flow path')
        refs = flow.get('modules')
        if not string_list(refs) or not refs or any(ref not in ids for ref in refs):
            errors.append(f'{flow["id"]}: unknown or missing flow module')
    if len(flow_ids) != len(set(flow_ids)):
        errors.append('duplicate flow ids')
    return errors


def state_errors(data, template):
    if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        return ['state must be an object with schema_version 1']
    errors = []
    if data.get('project') != (None if template else 'Agentix'):
        errors.append('unexpected state project identity')
    for field in ('phase', 'review_scope'):
        if not isinstance(data.get(field), str) or not data[field]:
            errors.append(f'missing state {field}')
    for field in ('implemented', 'planned'):
        if not string_list(data.get(field)):
            errors.append(f'state {field} must be a string list')
    baseline = data.get('git_baseline')
    if 'git_baseline' not in data or (baseline is not None and (
        not isinstance(baseline, str) or not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', baseline)
    )):
        errors.append('invalid Git baseline format')
    if data.get('freshness') not in ('unverified', 'manually-reviewed'):
        errors.append('invalid freshness status')
    try:
        if not (template and data.get('updated_at') is None):
            value = data['updated_at']
            if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
                raise ValueError('invalid date format')
            date.fromisoformat(value)
    except (KeyError, ValueError, TypeError):
        errors.append('invalid state update date')
    validation = data.get('validation')
    if not isinstance(validation, dict):
        return errors + ['missing validation object']
    if validation.get('status') not in ('not-run', 'passed', 'failed'):
        errors.append('invalid validation status')
    for field in ('commands', 'limitations'):
        if not string_list(validation.get(field)):
            errors.append(f'validation {field} must be a string list')
    if validation.get('status') == 'passed' and not validation.get('commands'):
        errors.append('passed validation needs executed commands')
    return errors


def diagram_errors(text):
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith('%%')]
    if not lines or lines[0] != 'flowchart TD':
        return ['diagram must start with flowchart TD']
    nodes, edges = set(), []
    errors = []
    for line in lines[1:]:
        node = re.fullmatch(r'([A-Za-z][A-Za-z0-9_]*)\[[^\[\]]+\]', line)
        edge = re.fullmatch(r'([A-Za-z][A-Za-z0-9_]*) -->\s*(?:\|[^|]+\|\s*)?([A-Za-z][A-Za-z0-9_]*)', line)
        if node:
            if node[1] in nodes:
                errors.append(f'duplicate diagram node: {node[1]}')
            nodes.add(node[1])
        elif edge:
            edges.append(edge.groups())
        else:
            errors.append(f'unsupported diagram statement: {line}')
    if not nodes or not edges:
        errors.append('diagram needs nodes and relationships')
    if any(a not in nodes or b not in nodes for a, b in edges):
        errors.append('diagram edge references an undeclared node')
    return errors


def validate(root):
    root = Path(root).resolve()
    errors = []
    for name in REQUIRED_FILES:
        if not (root / name).is_file():
            errors.append(f'missing required file: {name}')
    for name in REQUIRED_DIRS:
        if not (root / name).is_dir():
            errors.append(f'missing required directory: {name}')
    for path in source_files(root):
        if path.suffix not in {'.md', '.json', '.mmd', '.py'}:
            continue
        relative = path.relative_to(root)
        if not path.resolve().is_relative_to(root):
            errors.append(f'{relative}: file resolves outside the repository')
            continue
        try:
            text = path.read_text(encoding='utf-8')
            found = []
            if text and not text.endswith('\n'):
                found.append('missing final newline')
            if any(line.endswith((' ', '\t')) for line in text.splitlines()):
                found.append('trailing whitespace')
            if path.suffix == '.md':
                found += link_errors(path, root, text)
                if path.name == 'SKILL.md':
                    found += metadata_errors(path, text)
                for diagram in re.findall(r'^```mermaid\n(.*?)^```\s*$', text, re.M | re.S):
                    found += diagram_errors(diagram)
            elif path.suffix == '.json':
                data = json.loads(text, object_pairs_hook=strict_object, parse_constant=reject_constant)
                template = 'templates' in relative.parts
                if path.name == 'FILE_MAP.json':
                    found += map_errors(data, root, template)
                elif path.name == 'STATE.json':
                    found += state_errors(data, template)
            elif path.suffix == '.mmd':
                found += diagram_errors(text)
            errors += [f'{relative}: {error}' for error in found]
        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(f'{relative}: {exc}')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = validate(args.root)
    if errors:
        print('\n'.join(f'ERROR: {error}' for error in errors))
        return 1
    print('PASS: required paths, local links, JSON, skill metadata, maps, diagrams and whitespace')
    print('Scope: static scaffold only; freshness and full Mermaid rendering are not checked.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
