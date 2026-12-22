"""Unit tests for FlowMap fingerprinting and change detection (Milestone 3.1)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "skills" / "agentix-flowmap" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from change_detector import detect_changes
from file_fingerprint import (
    compute_source_snapshot_id,
    diff_fingerprints,
    scan_repository,
)
from flowmap_common import (
    FlowMapLimits,
    GENERATED_HANDOFF_REL_PATH,
    SNAPSHOT_REL_PATH,
    SYMBOL_MAP_REL_PATH,
    atomic_write_text,
    dumps_deterministic,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
        shell=False,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "FlowMap Test")
    _git(repo, "config", "user.email", "flowmap-test@example.invalid")
    _git(repo, "config", "commit.gpgsign", "false")


class TestChangesAndFingerprints(unittest.TestCase):
    def test_spaces_unicode_and_nested_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "unicode-repo"
            repo.mkdir()
            _init_git_repo(repo)

            nested = repo / "packages" / "module with spaces" / "dữ liệu"
            nested.mkdir(parents=True)
            space_file = nested / "my file name.py"
            unicode_file = nested / "tính_toán_αβγ.py"
            space_file.write_text("VALUE = 1\n", encoding="utf-8")
            unicode_file.write_text("TEXT = 'xin chào'\n", encoding="utf-8")

            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "initial unicode")

            space_file.write_text("VALUE = 2\n", encoding="utf-8")
            unicode_renamed = nested / "tính_toán_mới.py"
            _git(repo, "mv", str(unicode_file.relative_to(repo)), str(unicode_renamed.relative_to(repo)))

            result = detect_changes(repo)
            self.assertEqual(result["mode"], "git")
            rel_space = space_file.relative_to(repo).as_posix()
            rel_old = unicode_file.relative_to(repo).as_posix()
            rel_new = unicode_renamed.relative_to(repo).as_posix()

            self.assertIn(rel_space, result["modified"])
            self.assertIn(rel_space, result["unstaged"])
            self.assertIn({"from": rel_old, "to": rel_new, "status": "R"}, result["renamed"])
            self.assertIn(rel_new, result["changed_paths"])
            self.assertIn(rel_old, result["deleted_paths"])
            self.assertIn(rel_space, result["fingerprints"])
            self.assertIn(rel_new, result["fingerprints"])
            self.assertEqual(list(result["fingerprints"]), sorted(result["fingerprints"]))

    def test_copy_and_rename_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "copy-rename"
            repo.mkdir()
            _init_git_repo(repo)

            body = "".join(f"def func_{i}(x):\n    return x + {i}\n" for i in range(10))
            (repo / "orig.py").write_text(body, encoding="utf-8")
            (repo / "old_mod.py").write_text(body + "# distinct\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "seed")

            shutil.copy2(repo / "orig.py", repo / "copied.py")
            _git(repo, "add", "copied.py")
            _git(repo, "mv", "old_mod.py", "new_mod.py")

            result = detect_changes(repo)
            self.assertIn({"from": "orig.py", "to": "copied.py", "status": "C"}, result["copied"])
            self.assertIn({"from": "old_mod.py", "to": "new_mod.py", "status": "R"}, result["renamed"])
            self.assertIn("copied.py", result["staged"])
            self.assertIn("new_mod.py", result["staged"])
            self.assertIn("copied.py", result["changed_paths"])
            self.assertIn("new_mod.py", result["changed_paths"])
            self.assertIn("old_mod.py", result["deleted_paths"])
            self.assertNotIn("copied.py", result["added"])
            self.assertNotIn("old_mod.py", result["deleted"])

    def test_gitignore_respected_and_tracked_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "gitignore-repo"
            repo.mkdir()
            _init_git_repo(repo)

            (repo / ".gitignore").write_text("*.log\nignored_dir/\n", encoding="utf-8")
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "debug.log").write_text("should ignore\n", encoding="utf-8")
            ignored_dir = repo / "ignored_dir"
            ignored_dir.mkdir()
            (ignored_dir / "temp.txt").write_text("skip me\n", encoding="utf-8")
            (ignored_dir / "forced.py").write_text("tracked override\n", encoding="utf-8")

            _git(repo, "add", ".gitignore", "app.py")
            _git(repo, "add", "-f", "ignored_dir/forced.py")
            _git(repo, "commit", "-m", "init with gitignore")

            scan = scan_repository(repo)
            fps = scan["fingerprints"]
            self.assertIn("app.py", fps)
            self.assertIn(".gitignore", fps)
            self.assertIn("ignored_dir/forced.py", fps)
            self.assertNotIn("debug.log", fps)
            self.assertNotIn("ignored_dir/temp.txt", fps)
            self.assertGreaterEqual(scan["excluded_summary"].get("gitignored", 0), 2)

    def test_binary_and_excluded_suffix_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "bin-repo"
            repo.mkdir()
            (repo / "blob.dat").write_bytes(b"hdr\x00\x01\x02\x03")
            (repo / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
            (repo / "note.txt").write_text("plain text\n", encoding="utf-8")

            scan = scan_repository(repo)
            fps = scan["fingerprints"]
            self.assertEqual(fps["blob.dat"]["file_type"], "binary")
            self.assertIsNotNone(fps["blob.dat"]["sha256"])
            self.assertEqual(fps["note.txt"]["file_type"], "text")
            self.assertNotIn("image.png", fps)
            self.assertEqual(scan["excluded_summary"].get("excluded-suffix"), 1)

    def test_oversized_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "big-repo"
            repo.mkdir()
            (repo / "small.py").write_text("a = 1\n", encoding="utf-8")
            (repo / "large.py").write_text("x" * 2048, encoding="utf-8")

            scan = scan_repository(repo, limits=FlowMapLimits(max_file_bytes=256))
            fps = scan["fingerprints"]
            self.assertEqual(fps["small.py"]["file_type"], "text")
            self.assertIsNotNone(fps["small.py"]["sha256"])
            self.assertEqual(fps["large.py"]["file_type"], "oversized")
            self.assertIsNone(fps["large.py"]["sha256"])
            self.assertEqual(fps["large.py"]["size"], 2048)
            self.assertEqual(scan["excluded_summary"].get("oversized"), 1)

    def test_symlink_escape_blocked_and_internal_symlink_portable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "outside"
            outside.mkdir()
            secret_outside = outside / "secret.txt"
            secret_outside.write_text("do not read\n", encoding="utf-8")

            repo = base / "repo"
            repo.mkdir()
            real_file = repo / "real.py"
            real_file.write_text("x = 42\n", encoding="utf-8")

            os.symlink(secret_outside, repo / "escape_file.txt")
            os.symlink(outside, repo / "escape_dir")
            os.symlink(real_file, repo / "internal_link.py")

            scan = scan_repository(repo)
            fps = scan["fingerprints"]
            self.assertIn("real.py", fps)
            self.assertIn("internal_link.py", fps)
            self.assertEqual(fps["internal_link.py"]["file_type"], "symlink")
            self.assertNotIn("escape_file.txt", fps)
            self.assertNotIn("escape_dir", fps)
            self.assertEqual(scan["excluded_summary"].get("symlink-escape"), 2)
            # Ensure no absolute machine paths leaked in fingerprints.
            serialized = dumps_deterministic(scan)
            self.assertNotIn(str(base.resolve()), serialized)

    def test_secret_filename_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "secrets-repo"
            repo.mkdir()
            (repo / "app.py").write_text("ok = True\n", encoding="utf-8")
            (repo / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
            (repo / ".env.local").write_text("TOKEN=secret\n", encoding="utf-8")
            (repo / "server.key").write_text("PRIVATE\n", encoding="utf-8")
            (repo / "id_rsa").write_text("KEY\n", encoding="utf-8")
            (repo / "credentials.json").write_text("{}\n", encoding="utf-8")
            (repo / "secrets.yaml").write_text("a: b\n", encoding="utf-8")

            scan = scan_repository(repo)
            self.assertEqual(list(scan["fingerprints"]), ["app.py"])
            self.assertEqual(scan["excluded_summary"].get("secret-file"), 6)

    def test_generated_path_loop_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "gen-loop"
            repo.mkdir()
            _init_git_repo(repo)
            (repo / "src.py").write_text("x = 1\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "initial")

            before = detect_changes(repo)
            atomic_write_text(repo, SNAPSHOT_REL_PATH, '{"test": 1}\n')
            atomic_write_text(repo, SYMBOL_MAP_REL_PATH, '{"symbols": []}\n')
            atomic_write_text(repo, GENERATED_HANDOFF_REL_PATH, "# handoff\n")
            after = detect_changes(repo)

            self.assertEqual(before["source_snapshot_id"], after["source_snapshot_id"])
            self.assertFalse(after["git"]["dirty"])
            self.assertEqual(after["changed_paths"], [])
            self.assertEqual(after["deleted_paths"], [])
            self.assertEqual(after["untracked"], [])
            self.assertNotIn(SNAPSHOT_REL_PATH, after["fingerprints"])
            self.assertNotIn(SYMBOL_MAP_REL_PATH, after["fingerprints"])
            self.assertGreaterEqual(after["excluded_summary"].get("generated-artifact", 0), 1)

            # Even if generated paths are injected manually into a fingerprint dict,
            # compute_source_snapshot_id excludes them.
            polluted = dict(after["fingerprints"])
            polluted[SNAPSHOT_REL_PATH] = {
                "path": SNAPSHOT_REL_PATH,
                "size": 10,
                "sha256": "a" * 64,
                "file_type": "text",
                "language": "json",
            }
            self.assertEqual(compute_source_snapshot_id(polluted), before["source_snapshot_id"])

    def test_config_changes_and_snapshot_rename_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "config-rename"
            repo.mkdir()
            (repo / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
            (repo / "old_name.py").write_text("def compute():\n    return 123\n", encoding="utf-8")
            (repo / "empty_old.py").write_text("", encoding="utf-8")

            prev_scan = scan_repository(repo)
            prev_snapshot = {"file_fingerprints": prev_scan["fingerprints"]}

            (repo / "pyproject.toml").write_text("[project]\nname='demo2'\n", encoding="utf-8")
            (repo / "old_name.py").rename(repo / "new_name.py")
            (repo / "empty_old.py").rename(repo / "empty_new.py")

            changes = detect_changes(repo, previous_snapshot=prev_snapshot)
            self.assertEqual(changes["mode"], "filesystem-fallback")
            self.assertEqual(changes["config_changes"], ["pyproject.toml"])

            inferred = changes["since_snapshot"]["renamed_inferred"]
            self.assertEqual(len(inferred), 1)
            self.assertEqual(inferred[0]["from"], "old_name.py")
            self.assertEqual(inferred[0]["to"], "new_name.py")
            self.assertGreater(inferred[0]["size"], 0)
            # Empty 0-byte files must NOT be inferred as renames.
            self.assertIn("empty_old.py", changes["since_snapshot"]["deleted"])
            self.assertIn("empty_new.py", changes["since_snapshot"]["added"])

    def test_submodule_dir_not_traversed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "submod-repo"
            repo.mkdir()
            (repo / "main.py").write_text("print(1)\n", encoding="utf-8")
            sub = repo / "vendor" / "sublib"
            sub.mkdir(parents=True)
            (sub / ".git").write_text("gitdir: ../../.git/modules/sublib\n", encoding="utf-8")
            (sub / "inside.py").write_text("SHOULD_NOT_SCAN = True\n", encoding="utf-8")

            scan = scan_repository(repo)
            self.assertEqual(list(scan["fingerprints"]), ["main.py"])
            self.assertEqual(scan["excluded_summary"].get("submodule"), 1)

    def test_deterministic_snapshot_id_and_diff_ignores_mtime(self) -> None:
        fp_a = {
            "b.py": {"path": "b.py", "size": 5, "sha256": "1" * 64, "file_type": "text", "mtime_ns": 100},
            "a.py": {"path": "a.py", "size": 3, "sha256": "2" * 64, "file_type": "text", "mtime_ns": 100},
        }
        fp_b = {
            "a.py": {"path": "a.py", "size": 3, "sha256": "2" * 64, "file_type": "text", "mtime_ns": 999},
            "b.py": {"path": "b.py", "size": 5, "sha256": "1" * 64, "file_type": "text", "mtime_ns": 999},
        }
        self.assertEqual(compute_source_snapshot_id(fp_a), compute_source_snapshot_id(fp_b))
        self.assertEqual(
            diff_fingerprints(fp_a, fp_b),
            {"added": [], "modified": [], "deleted": []},
        )


if __name__ == "__main__":
    unittest.main()
