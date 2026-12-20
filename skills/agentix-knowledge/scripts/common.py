"""Shared, dependency-free knowledge parsing, validation and catalog generation."""

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
STATES = ('planned', 'draft', 'verified', 'outdated', 'deprecated')
SLUG = r'[a-z0-9]+(?:-[a-z0-9]+)*'


class KnowledgeError(ValueError):
    """Invalid knowledge data or unsupported request."""


def fail(message):
    raise KnowledgeError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            fail(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def loads(text):
    try:
        return json.loads(text, object_pairs_hook=unique_object,
                          parse_constant=lambda value: fail(f'invalid JSON constant: {value}'))
    except json.JSONDecodeError as exc:
        raise KnowledgeError(f'invalid JSON: {exc}') from exc


def read_json(path):
    return loads(Path(path).read_text(encoding='utf-8'))


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + '\n'


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def safe_file(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative:
        fail('invalid relative file path')
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        fail(f'unsafe path: {relative}')
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        fail(f'missing or unsafe file: {relative}')
    return target


def check_date(value, label):
    try:
        if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
            raise ValueError('expected YYYY-MM-DD')
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise KnowledgeError(f'{label}: invalid date') from exc
    if parsed > date.today():
        fail(f'{label}: future date')
    return parsed


def check_schema(value, schema, label='metadata'):
    """Execute only the JSON Schema keywords used by knowledge.schema.json.

    Unsupported keywords fail closed. This is not a general JSON Schema engine.
    """
    supported = {'$schema', 'title', 'type', 'enum', 'minLength', 'maxLength',
                 'pattern', 'format', 'properties', 'required', 'additionalProperties',
                 'items', 'minItems', 'uniqueItems'}
    if set(schema) - supported:
        fail(f'{label}: unsupported schema keywords {sorted(set(schema) - supported)}')
    kinds = schema.get('type', [])
    kinds = [kinds] if isinstance(kinds, str) else kinds
    actual = {str: 'string', dict: 'object', list: 'array', type(None): 'null'}.get(type(value))
    if kinds and actual not in kinds:
        fail(f'{label}: expected {kinds}')
    if 'enum' in schema and value not in schema['enum']:
        fail(f'{label}: unsupported value {value!r}')
    if isinstance(value, str):
        if not value.strip() or len(value) < schema.get('minLength', 0) or len(value) > schema.get('maxLength', float('inf')):
            fail(f'{label}: invalid string length or blank value')
        if 'pattern' in schema and not re.search(schema['pattern'], value):
            fail(f'{label}: invalid value format')
        if schema.get('format') == 'date':
            check_date(value, label)
        if schema.get('format') == 'uri':
            url = urlsplit(value)
            if url.scheme != 'https' or not url.netloc or url.username or url.password:
                fail(f'{label}: source must be an HTTPS URL without credentials; use https://doi.org/ for DOIs')
    if isinstance(value, list):
        if len(value) < schema.get('minItems', 0):
            fail(f'{label}: too few items')
        if schema.get('uniqueItems') and len({encode(item) for item in value}) != len(value):
            fail(f'{label}: duplicate items')
        for i, item in enumerate(value):
            check_schema(item, schema.get('items', {}), f'{label}[{i}]')
    if isinstance(value, dict):
        for key in schema.get('required', []):
            if key not in value:
                fail(f'{label}: missing {key}')
        properties = schema.get('properties', {})
        extra = schema.get('additionalProperties', True)
        for key, item in value.items():
            if key in properties:
                check_schema(item, properties[key], f'{label}.{key}')
            elif extra is False:
                fail(f'{label}: unexpected field {key}')
            elif isinstance(extra, dict):
                check_schema(item, extra, f'{label}.{key}')


def validate_taxonomy(data):
    if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data['schema_version'] != 1 or not isinstance(data.get('domains'), list):
        fail('invalid taxonomy structure')
    domains = {}
    for domain in data['domains']:
        if not isinstance(domain, dict) or set(domain) != {'id', 'title', 'parent', 'topics'}:
            fail('invalid taxonomy domain fields')
        name = domain['id']
        if not isinstance(name, str) or not re.fullmatch(SLUG, name) or name in domains:
            fail('invalid or duplicate domain id')
        if not isinstance(domain['title'], str) or not domain['title'].strip():
            fail(f'{name}: missing domain title')
        topics = domain['topics']
        if not isinstance(topics, list) or not topics or any(not isinstance(t, str) or not t.strip() for t in topics):
            fail(f'{name}: invalid intended topics')
        parent = domain['parent']
        if parent is not None and not isinstance(parent, str):
            fail(f'{name}: invalid domain parent')
        domains[name] = domain
    for name in domains:
        current, visited = name, set()
        while current is not None:
            if current not in domains or current in visited:
                fail(f'{name}: unknown parent or domain cycle')
            visited.add(current)
            current = domains[current]['parent']
    return sorted(domains.values(), key=lambda domain: domain['id'])


def taxonomy(root):
    return validate_taxonomy(read_json(root / 'taxonomy.json'))


def sections(body):
    """Split level-two headings, ignoring headings within fenced code."""
    result, lines, current, fence = {}, [], None, None
    for line in body.splitlines(keepends=True):
        marker = re.match(r'^\s*(`{3,}|~{3,})(.*)$', line.rstrip('\n'))
        if marker:
            token, tail = marker.groups()
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not tail.strip():
                fence = None
        heading = re.fullmatch(r'## ([^\n]+)\n?', line) if fence is None and not marker else None
        if heading:
            if current is not None:
                result[current] = ''.join(lines).strip()
            current = re.sub(r'[^\w]+', '-', heading[1].casefold()).strip('-')
            if not current or current in result:
                fail(f'duplicate or invalid section heading: {heading[1]}')
            lines = []
        elif current is not None:
            lines.append(line)
    if fence is not None:
        fail('unclosed code fence')
    if current is not None:
        result[current] = ''.join(lines).strip()
    return result


def parse_entry(text):
    match = re.match(r'\A---\n(.*?)\n---\n(.*)\Z', text, re.S)
    if not match:
        fail('entry needs JSON frontmatter between --- delimiters')
    metadata = loads(match[1])
    body = match[2].strip()
    return metadata, body, sections(body)


def validate_metadata(metadata, schema, domains):
    check_schema(metadata, schema)
    if metadata['domain'] not in domains:
        fail(f'invalid domain: {metadata["domain"]}')
    for technology in metadata['technology_versions']:
        if not re.fullmatch(SLUG, technology):
            fail(f'invalid technology key: {technology}')
    if metadata['verification_status'] == 'verified':
        if not metadata['sources'] or not metadata['last_verified'] or not metadata['promotion_approval']:
            fail('verified entry requires sources, last_verified and promotion approval evidence')
        verified = check_date(metadata['last_verified'], 'last_verified')
        if any(check_date(s['accessed_at'], 'accessed_at') > verified for s in metadata['sources']):
            fail('source access is later than last verification')


def build_catalog(root):
    root = Path(root).resolve()
    domains = taxonomy(root)
    schema = read_json(root / 'schemas/knowledge.schema.json')
    records, seen = [], set()
    for path in sorted((root / 'references').rglob('*.md')):
        if path == root / 'references/README.md':
            continue
        relative = path.relative_to(root).as_posix()
        try:
            text = safe_file(root, relative).read_text(encoding='utf-8')
            metadata, body, parts = parse_entry(text)
            validate_metadata(metadata, schema, {d['id'] for d in domains})
            if path.parent != root / 'references' / metadata['domain']:
                fail('entry must live directly in references/<domain>/')
            if metadata['id'] in seen:
                fail(f'duplicate entry id: {metadata["id"]}')
            seen.add(metadata['id'])
            summary = parts.get('summary', '')
            if not summary or len(summary) > 1000 or '\n' in summary:
                fail('Summary must be one nonempty paragraph, at most 1000 characters')
            if not body.startswith(f'# {metadata["title"]}\n'):
                fail('entry H1 must match title')
            records.append({**metadata, 'summary': summary, 'path': relative,
                            'sections': list(parts), 'content_sha256': digest(text)})
        except (ValueError, OSError) as exc:
            raise KnowledgeError(f'{relative}: {exc}') from exc
    for record in records:
        for related in record['related_entries']:
            if related not in seen or related == record['id']:
                fail(f'{record["id"]}: broken or self related-entry reference: {related}')
    return {'schema_version': 1, 'domains': domains,
            'entries': sorted(records, key=lambda record: record['id'])}


def generated_files(catalog):
    entries = catalog['entries']
    index = ['# Knowledge index', '', 'Generated by `scripts/index.py`; edit entries or taxonomy, then rebuild.', '',
             'Read the [coverage tracker](COVERAGE.md) for intended domains and gaps, the [entry contract](references/README.md) for authoring, and run [search.py](scripts/search.py) with --help for retrieval options.', '',
             '| Domain | Entry | Status | Versions |', '| --- | --- | --- | --- |']
    for entry in entries:
        versions = '; '.join(f'{key}={",".join(values)}' for key, values in sorted(entry['technology_versions'].items())) or 'Conceptual; no software compatibility claim'
        index.append(f'| {entry["domain"]} | [{entry["title"]}]({entry["path"]}) | {entry["verification_status"]} | {versions} |')
    coverage = ['# Knowledge coverage', '', 'Generated from taxonomy and entry metadata. Counts are direct entries per domain, not topic completion or quality scores. Parent totals are not rolled up. A zero-entry domain is planned coverage.', '',
                f'Total entries: **{len(entries)}**. Verified entries: **{sum(e["verification_status"] == "verified" for e in entries)}**.', '',
                '| Domain | Parent | Planned | Draft | Verified | Outdated | Deprecated | Intended topics |',
                '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for domain in catalog['domains']:
        counts = [sum(e['domain'] == domain['id'] and e['verification_status'] == state for e in entries) for state in STATES]
        coverage.append('| ' + ' | '.join([domain['id'], domain['parent'] or '—', *map(str, counts), '; '.join(domain['topics'])]) + ' |')
    return {'catalog.json': encode(catalog), 'INDEX.md': '\n'.join(index) + '\n',
            'COVERAGE.md': '\n'.join(coverage) + '\n'}


def stale_artifacts(root, artifacts):
    return [name for name, expected in artifacts.items()
            if not (root / name).is_file() or (root / name).read_text(encoding='utf-8') != expected]
