# Troubleshooting

## Knowledge validation fails

Run:

```sh
python3 agentix.py knowledge-validate
```

If catalog metadata is stale, use the project workflow and inspect `skills/agentix-knowledge/`. Do not manually edit generated catalog files.

## FlowMap reports stale state

A stale status means source files changed since the recorded snapshot. Review with:

```sh
python3 agentix.py flowmap changes --root .
python3 agentix.py flowmap drift --root .
python3 agentix.py flowmap sync --root . --dry-run
```

Apply synchronization only after approval.

## Installer destination conflict

A preview conflict means the destination exists but is not owned by the Agentix manifest. Do not use `--replace-existing` until the file and owner are known. Move or back up the unrelated file, then retry.

## Installer lock is reported

`.agentix-install/lock` may indicate an active installer or stale lock. An active process should finish before retrying. If no process is active, inspect the lock manually and remove it only after backup and owner review.

## Git operations fail

Verify Git is installed and this is a Git repository:

```sh
git --version
git status --short --branch
```

Static FlowMap analysis can operate outside Git, but repository freshness and change detection are limited without Git.

## Optional dependencies fail

Core runtime and knowledge retrieval do not require NumPy, SciPy, scikit-learn or PyTorch. Optional numerical tests require the documented environment files and should not block ordinary installation.

## Native agent activation is untested

A successfully installed skill directory is not a live platform activation test. Run the platform-specific probe in the actual host agent and report the result explicitly.
