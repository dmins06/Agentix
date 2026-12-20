#!/usr/bin/env python3
"""Validate entries and detect stale generated artifacts; never fetch sources."""

import argparse
import sys
from pathlib import Path

from common import ROOT, build_catalog, generated_files, parse_entry, read_json, stale_artifacts, validate_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        catalog = build_catalog(args.root)
        template, _, _ = parse_entry((args.root / 'templates/knowledge-entry.md').read_text(encoding='utf-8'))
        validate_metadata(template, read_json(args.root / 'schemas/knowledge.schema.json'),
                          {d['id'] for d in catalog['domains']})
        stale = stale_artifacts(args.root, generated_files(catalog))
        if stale:
            raise ValueError('stale or missing artifacts: ' + ', '.join(stale) + '; run index.py')
        print(f'PASS: {len(catalog["entries"])} entries, taxonomy, schema, template, relationships and catalog freshness')
        print('Source claims and promotion approval require review; metadata validation cannot establish truth.')
        return 0
    except (OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
