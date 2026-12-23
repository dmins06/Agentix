"""Create an owner-only local snapshot before changing evaluated runtime code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"__pycache__", ".venv", ".venv-ml", ".pytest_cache", "node_modules"}


def snapshot(destination, brain=None, workspaces=None):
    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Private preservation archive must be outside the repository")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    entries = {}
    for name in ("integration", "skills", "evaluation", "docs", "tests", "scripts", ".agentix"):
        for path in (ROOT / name).rglob("*"):
            if path.is_file() and not path.is_symlink() and not EXCLUDED.intersection(path.parts):
                entries["repository/" + path.relative_to(ROOT).as_posix()] = path
    for path in ROOT.iterdir():
        if path.is_file() and not path.name.startswith(".env"):
            entries["repository/" + path.name] = path
    conversation_ids = set()
    for path in (ROOT / "evaluation/results/raw").glob("*/*.json"):
        record = json.loads(path.read_text())
        if record.get("subagent_conversation_id"):
            conversation_ids.add(record["subagent_conversation_id"])
    ledger_path = ROOT / "docs/evaluation/phase-6-attempt-ledger.json"
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
        conversation_ids.update(attempt["conversation_id"] for attempt in ledger["attempts"])
        conversation_ids.add(ledger["source_orchestrator_conversation_id"])
    missing_transcripts = []
    if brain:
        for conversation_id in sorted(conversation_ids):
            folder = brain / conversation_id
            if not (folder / ".system_generated/logs/transcript.jsonl").is_file():
                missing_transcripts.append(conversation_id)
            for path in folder.rglob("*"):
                if path.is_file() and not path.is_symlink() and not EXCLUDED.intersection(path.parts):
                    entries[f"host-evidence/{conversation_id}/" + path.relative_to(folder).as_posix()] = path
    for folder in workspaces or []:
        for path in folder.rglob("*"):
            if path.is_file() and not path.is_symlink() and not EXCLUDED.intersection(path.parts):
                entries[f"workspaces/{folder.name}/" + path.relative_to(folder).as_posix()] = path
    hashes = {}
    descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as stream, zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(entries.items()):
            data = path.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            metadata = zipfile.ZipInfo(name, (2026, 12, 23, 0, 0, 0))
            metadata.compress_type = zipfile.ZIP_DEFLATED
            metadata.external_attr = 0o600 << 16
            archive.writestr(metadata, data)
        archive.writestr("MANIFEST.json", json.dumps(hashes, indent=2) + "\n")
    with zipfile.ZipFile(destination) as archive:
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Archive integrity failed: {name}")
    return {
        "schema_version": 1, "classification": "private-do-not-publish",
        "archive_name": destination.name, "archive_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "file_count": len(hashes), "conversation_count": len(conversation_ids),
        "missing_transcript_ids": missing_transcripts, "archive_verified": True,
        "runtime_snapshot_sha256": {name.removeprefix("repository/"): value for name, value in hashes.items()
                                    if name.startswith(("repository/integration/", "repository/skills/"))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--brain", type=Path)
    parser.add_argument("--workspace", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(snapshot(args.destination, args.brain, args.workspace), indent=2))


if __name__ == "__main__":
    main()
