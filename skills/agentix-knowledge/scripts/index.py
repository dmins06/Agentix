#!/usr/bin/env python3
"""Generate the catalog, routing index and coverage from validated entries."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from common import ROOT, build_catalog, generated_files, stale_artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--check', action='store_true', help='Reject missing/stale artifacts without writing')
    args = parser.parse_args(argv)
    try:
        catalog = build_catalog(args.root)
        artifacts = generated_files(catalog)
        stale = stale_artifacts(args.root, artifacts)
        if args.check:
            if stale:
                raise ValueError('stale or missing artifacts: ' + ', '.join(stale) + '; run index.py')
        else:
            for name in stale:
                # One atomic replacement per artifact; interrupted sets fail --check.
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=args.root,
                                                     prefix='.index-', delete=False) as handle:
                        temporary = handle.name
                        handle.write(artifacts[name])
                    os.replace(temporary, args.root / name)
                finally:
                    if temporary and Path(temporary).exists():
                        Path(temporary).unlink()
        print(f'PASS: {len(catalog["entries"])} entries; generated artifacts {"current" if args.check else "synchronized"}')
        return 0
    except (OSError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
