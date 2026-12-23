#!/usr/bin/env python3
"""Run bundled Agentix engines without depending on the working directory."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=(root / "VERSION").read_text().strip())
    parser.add_argument("engine", choices=("integration", "flowmap", "knowledge", "knowledge-validate"))
    args, remaining = parser.parse_known_args()
    sys.dont_write_bytecode = True
    sys.argv = [sys.argv[0], *remaining]
    if args.engine == "integration":
        sys.path.insert(0, str(root))
        runpy.run_module("integration.cli", run_name="__main__")
    else:
        scripts = {
            "flowmap": "skills/agentix-flowmap/scripts/flowmap.py",
            "knowledge": "skills/agentix-knowledge/scripts/search.py",
            "knowledge-validate": "skills/agentix-knowledge/scripts/validate.py",
        }
        script = root / scripts[args.engine]
        sys.path.insert(0, str(script.parent))
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
