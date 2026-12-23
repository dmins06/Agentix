#!/usr/bin/env python3
"""Preview-first, standard-library installer for Agentix local skills."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path, PurePosixPath

SKILLS = ("diminn-workflow", "agentix-knowledge", "agentix-flowmap")
PLATFORMS = {
    "antigravity": (".agents/skills", ".gemini/config/skills", "agy"),
    "codex": (".agents/skills", ".agents/skills", "codex"),
    "claude-code": (".claude/skills", ".claude/skills", "claude"),
    "gemini-cli": (".gemini/skills", ".gemini/skills", "gemini"),
}
STATE = ".agentix-install"
RUNTIME = ".agentix-runtime"


class InstallError(ValueError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def no_links(path: Path) -> None:
    for component in (path, *path.parents):
        if component.is_symlink() or (hasattr(component, "is_junction") and component.is_junction()):
            raise InstallError(f"Symlink or junction refused: {component}")


def safe_path(base: Path, relative: str, *, metadata: bool = False) -> Path:
    parsed = PurePosixPath(relative)
    if not relative or "\\" in relative or ":" in relative or parsed.is_absolute() or any(part in {".", ".."} for part in relative.split("/")):
        raise InstallError(f"Unsafe path: {relative}")
    allowed = [RUNTIME + "/"]
    for project_dir, user_dir, _ in PLATFORMS.values():
        for directory in (project_dir, user_dir):
            allowed.extend(f"{directory}/{skill}/" for skill in (*SKILLS, "agentix-runtime"))
    if metadata:
        allowed.append(STATE + "/")
    if not any(relative.startswith(prefix) for prefix in allowed):
        raise InstallError(f"Path outside installer namespaces: {relative}")
    target = base / parsed
    no_links(target)
    if target.exists() and not target.is_file():
        raise InstallError(f"Expected a regular file: {target}")
    return target


def atomic_write(path: Path, data: bytes) -> None:
    no_links(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".agentix-write-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def check_manifest(base: Path, manifest: dict, *, verify: bool = True) -> None:
    if manifest.get("schema") != 1 or not isinstance(manifest.get("files"), dict):
        raise InstallError("Invalid installation manifest")
    for relative, expected in manifest["files"].items():
        target = safe_path(base, relative)
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise InstallError("Invalid manifest digest")
        if verify and (not target.is_file() or digest(target.read_bytes()) != expected):
            raise InstallError(f"Installer-owned file changed or missing; preserve and repair it first: {relative}")
    selections = manifest.get("selections", {})
    if not isinstance(selections, dict) or any(name not in PLATFORMS or not isinstance(skills, list) or any(skill not in SKILLS for skill in skills) for name, skills in selections.items()):
        raise InstallError("Invalid installation selections")


def read_manifest(base: Path) -> dict:
    path = safe_path(base, STATE + "/manifest.json", metadata=True)
    if not path.exists():
        return {"schema": 1, "version": None, "files": {}, "selections": {}}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    check_manifest(base, manifest)
    return manifest


def runtime_files(source: Path) -> dict[str, bytes]:
    files = {}
    for directory in ("integration", "skills"):
        for path in sorted((source / directory).rglob("*")):
            relative = path.relative_to(source)
            if "__pycache__" in relative.parts or any(part.startswith(".") for part in relative.parts):
                continue
            no_links(path)
            if path.is_file() and (directory == "skills" or path.suffix == ".py"):
                files[relative.as_posix()] = path.read_bytes()
    for name in ("agentix.py", "install.py", "VERSION"):
        no_links(source / name)
        files[name] = (source / name).read_bytes()
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        if (source / name).is_file():
            no_links(source / name)
            files[name] = (source / name).read_bytes()
    for skill in SKILLS:
        if f"skills/{skill}/SKILL.md" not in files:
            raise InstallError(f"Missing required skill: {skill}")
    return files


def payload(source: Path, selections: dict, scope: str) -> dict[str, bytes]:
    runtime = runtime_files(source)
    result = {f"{RUNTIME}/{name}": content for name, content in runtime.items()}
    for name, selected in selections.items():
        directory = PLATFORMS[name][0 if scope == "project" else 1]
        for skill in selected:
            prefix = f"skills/{skill}/"
            for relative, content in runtime.items():
                if relative.startswith(prefix):
                    result[f"{directory}/{skill}/{relative[len(prefix):]}"] = content
        relative_runtime = os.path.relpath(RUNTIME, f"{directory}/agentix-runtime").replace(os.sep, "/")
        companion = f"""---
name: agentix-runtime
description: Locate the installed Agentix runtime before invoking workflow, knowledge, FlowMap or recovery tools.
---

# Installed Agentix runtime

Resolve `{relative_runtime}` relative to this SKILL.md directory to obtain the runtime directory.
Read the selected original skills in that runtime's `skills/` directory.
Use an absolute runtime path and an explicit target project path when invoking tools:

```text
python <runtime>/agentix.py knowledge \"retry safe ETL\" --metadata-only
python <runtime>/agentix.py knowledge-validate
python <runtime>/agentix.py flowmap status --root <project>
python <runtime>/agentix.py integration status --root <project>
```

Use Python 3.13. These are local tools; no MCP server or API key is needed.
Original skill instructions use checkout-relative commands; resolve those paths against the runtime, never the target project.
Preserve the original workflow and platform permission rules. Request write approval when the active host policy requires it.
"""
        result[f"{directory}/agentix-runtime/SKILL.md"] = companion.encode()
    return result


def save_backup(base: Path, manifest: dict, paths: set[str]) -> str:
    identifier = uuid.uuid4().hex
    saved = {}
    for relative in sorted(paths):
        target = safe_path(base, relative)
        if target.is_file():
            content = target.read_bytes()
            saved[relative] = digest(content)
            atomic_write(safe_path(base, f"{STATE}/backups/{identifier}/files/{relative}", metadata=True), content)
    record = {"schema": 1, "manifest": manifest, "files": saved}
    atomic_write(safe_path(base, f"{STATE}/backups/{identifier}/backup.json", metadata=True), json_bytes(record))
    return identifier


def restore_payload(base: Path, identifier: str) -> tuple[dict, dict[str, bytes]]:
    if not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise InstallError("Backup ID must be the 32-character identifier returned by the installer")
    prefix = f"{STATE}/backups/{identifier}"
    record = json.loads(safe_path(base, prefix + "/backup.json", metadata=True).read_text(encoding="utf-8"))
    if record.get("schema") != 1 or not isinstance(record.get("files"), dict):
        raise InstallError("Invalid backup record")
    manifest = record["manifest"]
    check_manifest(base, manifest, verify=False)
    result = {}
    for relative, expected in record["files"].items():
        safe_path(base, relative)
        content = safe_path(base, f"{prefix}/files/{relative}", metadata=True).read_bytes()
        if digest(content) != expected:
            raise InstallError(f"Backup integrity failed: {relative}")
        result[relative] = content
    if any(relative not in result or digest(result[relative]) != expected for relative, expected in manifest["files"].items()):
        raise InstallError("Backup does not match its owned-file manifest")
    return manifest, result


def execute(args: argparse.Namespace, *, source: Path | None = None, home: Path | None = None) -> dict:
    source = source or Path(__file__).resolve().parent
    base = Path(os.path.abspath(args.project if args.scope == "project" else (home or Path.home())))
    no_links(base)
    manifest = read_manifest(base)
    result = {"action": args.action, "scope": args.scope, "base": str(base), "os": platform.system(), "installed_version": manifest.get("version"), "detected_agents": {name: shutil.which(details[2]) is not None for name, details in PLATFORMS.items()}, "applied": False}
    if args.action in {"status", "validate"}:
        result.update(status="valid" if manifest["files"] else "not-installed", owned_files=len(manifest["files"]))
        return result
    current = set(manifest["files"])
    desired = {}
    next_manifest = {"schema": 1, "version": None, "files": {}, "selections": {}}
    if args.action in {"install", "upgrade"}:
        selections = {name: list(skills) for name, skills in manifest["selections"].items()}
        if args.action == "upgrade" and not current:
            raise InstallError("No installation to upgrade")
        if args.platform:
            names = list(PLATFORMS) if args.platform == "all" else [args.platform]
        elif selections:
            names = list(selections)
        else:
            names = [name for name, detected in result["detected_agents"].items() if detected]
            if not names:
                raise InstallError("No agent detected; select --platform explicitly")
        for name in names:
            selections[name] = sorted(set(selections.get(name, [])) | set(args.skills or SKILLS))
        desired = payload(source, selections, args.scope)
        next_manifest = {"schema": 1, "version": (source / "VERSION").read_text().strip(), "files": {name: digest(content) for name, content in desired.items()}, "selections": selections}
    elif args.action == "restore":
        if not args.backup_id:
            raise InstallError("restore requires --backup-id")
        next_manifest, desired = restore_payload(base, args.backup_id)
    elif args.action == "backup":
        if not current:
            raise InstallError("No installation to back up")
    conflicts = []
    for relative in sorted(current | set(desired)):
        target = safe_path(base, relative)
        if relative in desired and target.exists() and relative not in current:
            conflicts.append(relative)
    result.update(write_files=len(desired), remove_files=len(current - set(desired)), conflicts=conflicts, target_version=next_manifest.get("version"))
    if args.action == "backup":
        result.update(write_files=0, remove_files=0)
    if not args.apply:
        result["status"] = "preview"
        return result
    if conflicts and not args.replace_existing:
        raise InstallError("Unowned files would be replaced; review preview and explicitly use --replace-existing")
    state_dir = base / STATE
    no_links(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = state_dir / "lock"
    no_links(lock)
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise InstallError("Another installer is running, or a stale .agentix-install/lock requires manual review") from error
    try:
        if read_manifest(base) != manifest:
            raise InstallError("Installation changed during planning; retry")
        for relative in set(desired) - current:
            if safe_path(base, relative).exists() and relative not in conflicts:
                raise InstallError("Destination changed during planning; retry")
        backup_id = save_backup(base, manifest, current | set(conflicts))
        result["backup_id"] = backup_id
        if args.action != "backup":
            for relative, content in sorted(desired.items()):
                atomic_write(safe_path(base, relative), content)
            for relative in sorted(current - set(desired)):
                safe_path(base, relative).unlink()
            atomic_write(safe_path(base, STATE + "/manifest.json", metadata=True), json_bytes(next_manifest))
        result.update(applied=True, status="complete")
        return result
    finally:
        lock.rmdir()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--platform", choices=(*PLATFORMS, "all"))
    result.add_argument("--scope", choices=("project", "user"), default="project")
    result.add_argument("--project", type=Path, default=Path.cwd())
    result.add_argument("--action", choices=("install", "upgrade", "status", "validate", "backup", "restore", "uninstall"), default="install")
    result.add_argument("--skills", nargs="+", choices=SKILLS)
    result.add_argument("--apply", action="store_true")
    result.add_argument("--replace-existing", action="store_true")
    result.add_argument("--backup-id")
    result.add_argument("--version", action="version", version=(Path(__file__).resolve().parent / "VERSION").read_text().strip())
    return result


def main() -> int:
    try:
        result = execute(parser().parse_args())
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (InstallError, OSError, ValueError, KeyError, TypeError) as error:
        print(f"Agentix installer: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
