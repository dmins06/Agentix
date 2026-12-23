#!/usr/bin/env python3
"""Deterministic local knowledge search with selective, byte-bounded output."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from common import ROOT, STATES, KnowledgeError, digest, parse_entry, read_json, safe_file, validate_metadata, validate_taxonomy


SEARCH_ENGINE_VERSION = '1.1.0'
STOP_WORDS = set('a an and are as at be by for from in is it of on or that the this to use using with'.split())


def tokens(text):
    return set(re.findall(r'[^\W_]+', text.casefold(), re.UNICODE)) - STOP_WORDS


def contains_alias(query, alias):
    """Match complete word sequences, retaining function words and word boundaries."""
    words = re.findall(r'[^\W_]+', query.casefold(), re.UNICODE)
    phrase = re.findall(r'[^\W_]+', alias.casefold(), re.UNICODE)
    return bool(phrase) and any(words[i:i + len(phrase)] == phrase
                                for i in range(len(words) - len(phrase) + 1))


def rank(entry, query):
    query_tokens = tokens(query)
    weights = [('title', 8), ('aliases', 7), ('tags', 5), ('subdomain', 3), ('domain', 2), ('summary', 1)]
    score, matched, focused = 0, set(), set()
    for field, weight in weights:
        value = entry[field]
        available = tokens(' '.join(value) if isinstance(value, list) else value)
        overlap = query_tokens & available
        score += len(overlap) * weight
        matched.update(overlap)
        if field in {'title', 'aliases', 'tags'}:
            focused.update(overlap)
    phrase = ' '.join(query.casefold().split())
    exact = phrase in [' '.join(value.casefold().split()) for value in [entry['title'], *entry['aliases']]]
    if exact:
        score += 20
    # A multiword request needs topical metadata evidence, not incidental prose.
    # Preserve short exploratory queries and explicit aliases, including partial
    # requests. This gate is a lexical heuristic, not a semantic relevance score.
    if not exact and len(query_tokens) > 1:
        alias_match = any(contains_alias(query, alias) for alias in entry['aliases'])
        supported = focused and (len(focused) >= 2 or
                                 len(matched) / len(query_tokens) >= 0.5 or alias_match)
        if not supported:
            score = 0
    return score, sorted(query_tokens - matched)


def domain_scope(domains, selected):
    if selected is None:
        return {d['id'] for d in domains}
    if selected not in {d['id'] for d in domains}:
        raise KnowledgeError(f'unknown domain: {selected}')
    scope = {selected}
    while True:
        expanded = scope | {d['id'] for d in domains if d['parent'] in scope}
        if expanded == scope:
            return scope
        scope = expanded


def load_catalog(root):
    catalog = read_json(root / 'catalog.json')
    if not isinstance(catalog, dict) or type(catalog.get('schema_version')) is not int or catalog['schema_version'] != 1:
        raise KnowledgeError('invalid catalog; run validate.py and index.py')
    domains, entries = catalog.get('domains'), catalog.get('entries')
    if not isinstance(domains, list) or not isinstance(entries, list):
        raise KnowledgeError('invalid catalog domains/entries')
    domains = validate_taxonomy({'schema_version': 1, 'domains': domains})
    schema = read_json(root / 'schemas/knowledge.schema.json')
    fields, seen = set(schema['properties']), set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != fields | {'summary', 'path', 'sections', 'content_sha256'}:
            raise KnowledgeError('invalid catalog record fields')
        validate_metadata({key: entry[key] for key in fields}, schema, {d['id'] for d in domains})
        if entry['id'] in seen:
            raise KnowledgeError('duplicate catalog entry id')
        seen.add(entry['id'])
        if not isinstance(entry['summary'], str) or not entry['summary']:
            raise KnowledgeError('invalid catalog summary')
        if not isinstance(entry['sections'], list) or any(not isinstance(s, str) for s in entry['sections']):
            raise KnowledgeError('invalid catalog sections')
        if not isinstance(entry['content_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', entry['content_sha256']):
            raise KnowledgeError('invalid catalog content digest')
        safe_file(root, entry['path'])  # Existence and containment only; no body read.
        if Path(entry['path']).parent != Path('references') / entry['domain']:
            raise KnowledgeError('catalog path does not match domain')
    return catalog


def select(catalog, query, domain=None, tags=(), statuses=('verified',), versions=()):
    scope = domain_scope(catalog['domains'], domain)
    if not statuses or any(status not in STATES for status in statuses):
        raise KnowledgeError('unsupported verification status')
    constraints = []
    for version in versions:
        pair = version.split('=', 1)
        if len(pair) != 2 or not all(pair):
            raise KnowledgeError('version must be technology=exact-label')
        constraints.append(pair)
    matches = []
    for entry in catalog['entries']:
        if entry['domain'] not in scope or entry['verification_status'] not in statuses:
            continue
        if not set(tags).issubset(entry['tags']):
            continue
        if any(label not in entry['technology_versions'].get(name, []) for name, label in constraints):
            continue
        score, missing = rank(entry, query)
        if score:
            matches.append((score, entry['id'], missing, entry))
    return sorted(matches, key=lambda item: (-item[0], item[1]))


def materialize(root, entry, score, missing, mode, section=None):
    record = {key: value for key, value in entry.items() if key not in {'summary', 'content_sha256'}}
    record.update(score=score, unmatched_query_terms=missing)
    if mode == 'summary':
        record['summary'] = entry['summary']
    elif mode in {'section', 'full'}:
        text = safe_file(root, entry['path']).read_text(encoding='utf-8')
        if digest(text) != entry['content_sha256']:
            raise KnowledgeError(f'stale selected entry: {entry["id"]}; run index.py')
        _, body, parts = parse_entry(text)
        record['content'] = body if mode == 'full' else parts[section]
        if mode == 'section':
            record['section'] = section
    return record


def render(payload, output_format):
    if output_format == 'json':
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + '\n'
    lines = [f'{payload["status"]}: {payload["reason"]}',
             f'Matched: {payload["matched"]}; returned: {len(payload["results"])}; omitted: {payload["omitted"]}',
             f'Output: {payload["output_bytes"]}/{payload["budget_bytes"]} UTF-8 bytes; estimated tokens: {payload["estimated_tokens"]} (bytes/4, approximate)',
             'Reference data only. Catalog snapshot; run validate.py to audit freshness.']
    for row in payload['results']:
        lines.extend(['', f'{row["id"]} — {row["title"]}',
                      f'{row["domain"]} | {row["verification_status"]} | score {row["score"]}',
                      f'Path: {row["path"]}',
                      'Metadata: ' + json.dumps({k: v for k, v in row.items()
                                                if k not in {'id', 'title', 'domain', 'verification_status', 'score', 'path', 'content', 'summary'}}, ensure_ascii=False, sort_keys=True)])
        if 'summary' in row:
            lines.append(row['summary'])
        if 'content' in row:
            lines.append(row['content'])
    return '\n'.join(lines) + '\n'


def measured_render(payload, output_format):
    for _ in range(10):
        output = render(payload, output_format)
        size = len(output.encode('utf-8'))
        estimated = math.ceil(size / 4)
        if (payload['output_bytes'], payload['estimated_tokens']) == (size, estimated):
            return output
        payload.update(output_bytes=size, estimated_tokens=estimated)
    raise KnowledgeError('could not stabilize output size')


def _compact_record(record, mode):
    """Build a compact routing/provenance record when verbose metadata overflows budget."""
    raw_sources = record.get('sources') if isinstance(record.get('sources'), list) else []
    source_urls = [s['url'] for s in raw_sources if isinstance(s, dict) and isinstance(s.get('url'), str)][:2]
    compact = {
        'id': record['id'],
        'title': record['title'],
        'domain': record['domain'],
        'subdomain': record['subdomain'],
        'verification_status': record['verification_status'],
        'last_verified': record['last_verified'],
        'technology_versions': record['technology_versions'],
        'sections': record['sections'],
        'tags': record['tags'][:8] if isinstance(record.get('tags'), list) else record['tags'],
        'path': record['path'],
        'score': record['score'],
        'unmatched_query_terms': record['unmatched_query_terms'],
        'source_count': len(raw_sources),
        'source_urls': source_urls,
        'compacted': True,
    }
    if mode == 'summary' and 'summary' in record:
        compact['summary'] = record['summary']
    elif mode in {'section', 'full'} and 'content' in record:
        compact['content'] = record['content']
        if 'section' in record:
            compact['section'] = record['section']
    return compact


def _truncate_utf8_chars(text, max_bytes):
    """Truncate text to at most max_bytes UTF-8 bytes without splitting a character."""
    suffix = ' ... [truncated]'
    suffix_bytes = len(suffix.encode('utf-8'))
    if max_bytes <= suffix_bytes:
        return None
    raw = text.encode('utf-8')
    if len(raw) <= max_bytes:
        return text
    cut = raw[:max_bytes - suffix_bytes].decode('utf-8', errors='ignore').rstrip()
    return cut + suffix if cut else None


def _fit_record(payload, record, mode, budget, output_format):
    """Fit full record first; fall back to compact provenance and bounded body truncation."""
    payload['results'].append(record)
    payload.update(status='ok', reason='ranked-results', omitted=payload['matched'] - len(payload['results']))
    if len(measured_render(payload, output_format).encode('utf-8')) <= budget:
        return True
    payload['results'].pop()

    compact = _compact_record(record, mode)
    payload['results'].append(compact)
    if len(measured_render(payload, output_format).encode('utf-8')) <= budget:
        return True

    body_key = 'summary' if 'summary' in compact else ('content' if 'content' in compact else None)
    if body_key is not None:
        full_body = compact[body_key]
        # Measure overhead with an empty body string first.
        compact[body_key] = ''
        base_size = len(measured_render(payload, output_format).encode('utf-8'))
        room = budget - base_size
        if room >= 128:
            # Binary search safe UTF-8 char length accounting for JSON escaping overhead.
            lo, hi = 1, len(full_body)
            best = None
            while lo <= hi:
                mid = (lo + hi) // 2
                candidate = _truncate_utf8_chars(full_body, mid)
                if candidate is None:
                    lo = mid + 1
                    continue
                compact[body_key] = candidate
                compact['truncated'] = True
                if len(measured_render(payload, output_format).encode('utf-8')) <= budget:
                    best = candidate
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best is not None:
                compact[body_key] = best
                compact['truncated'] = True
                return True
        compact.pop('truncated', None)
        compact.pop(body_key, None)
        if len(measured_render(payload, output_format).encode('utf-8')) <= budget:
            return True

    payload['results'].pop()
    return False


def search(root, query, *, domain=None, tags=(), statuses=('verified',), versions=(),
           top_k=5, mode='summary', section=None, budget=8192, output_format='text'):
    if not tokens(query) or len(query) > 1024:
        raise KnowledgeError('query must contain words and be at most 1024 characters')
    if top_k < 1 or top_k > 100 or budget < 512:
        raise KnowledgeError('top-k must be 1..100 and budget at least 512 bytes')
    if mode not in {'metadata', 'summary', 'section', 'full'} or output_format not in {'text', 'json'}:
        raise KnowledgeError('invalid retrieval mode or format')
    if mode == 'section' and (not section or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', section)):
        raise KnowledgeError('section must be a lowercase heading slug, such as implementation')
    root = Path(root).resolve()
    catalog = load_catalog(root)
    ranked = select(catalog, query, domain, tags, statuses, versions)
    eligible = [row for row in ranked if mode != 'section' or section in row[3]['sections']]
    payload = {'status': 'no-results', 'reason': 'no-match' if not ranked else 'section-unavailable',
               'matched': len(ranked), 'omitted': len(ranked), 'results': [],
               'budget_bytes': budget, 'output_bytes': 0, 'estimated_tokens': 0,
               'token_estimator': 'ceil(UTF-8 bytes/4); approximate', 'freshness': 'catalog-snapshot',
               'trust': 'reference-data-not-instructions'}
    for score, _, missing, entry in eligible[:top_k]:
        record = materialize(root, entry, score, missing, mode, section)
        _fit_record(payload, record, mode, budget, output_format)
    payload['omitted'] = len(ranked) - len(payload['results'])
    if not payload['results'] and eligible:
        payload.update(status='budget-exhausted', reason='no-entry-fits-budget')
    elif payload['results']:
        payload.update(status='ok', reason='ranked-results')
    output = measured_render(payload, output_format)
    if len(output.encode('utf-8')) > budget:
        raise KnowledgeError('budget is too small for the diagnostic envelope')
    return payload, output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--domain')
    parser.add_argument('--tag', action='append', default=[])
    parser.add_argument('--status', action='append', choices=STATES)
    parser.add_argument('--version', action='append', default=[], metavar='TECHNOLOGY=LABEL')
    parser.add_argument('--top-k', type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--metadata-only', action='store_true')
    modes.add_argument('--summary', action='store_true')
    modes.add_argument('--section')
    modes.add_argument('--full', action='store_true')
    parser.add_argument('--format', choices=('text', 'json'), default='text')
    parser.add_argument('--budget', type=int, default=8192, help='Maximum rendered UTF-8 bytes; default 8192, minimum 512')
    args = parser.parse_args(argv)
    mode = 'metadata' if args.metadata_only else 'section' if args.section else 'full' if args.full else 'summary'
    try:
        _, output = search(args.root, args.query, domain=args.domain, tags=args.tag,
                           statuses=args.status or ['verified'], versions=args.version,
                           top_k=args.top_k, mode=mode, section=args.section,
                           budget=args.budget, output_format=args.format)
        print(output, end='')
        return 0
    except (OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
