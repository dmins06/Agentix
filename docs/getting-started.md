# Getting started

## Prerequisites

- Python 3.10 or newer
- Git for repository-aware FlowMap operations
- An existing project directory

Core Agentix commands use Python standard library modules. Optional numerical or ML dependencies are not required for installation or knowledge retrieval.

## Preview installation

The installer is preview-first by default.

```sh
python3 install.py --platform antigravity --scope project --action install
python3 install.py --platform codex --scope project --action install
python3 install.py --platform claude-code --scope project --action install
python3 install.py --platform gemini-cli --scope project --action install
```

Review `write_files`, `remove_files`, and `conflicts`. Apply only the reviewed plan:

```sh
python3 install.py --platform antigravity --scope project --action install --apply
```

For user-level installation:

```sh
python3 install.py --platform antigravity --scope user --action install --apply
```

Windows PowerShell can use `py install.py ...` if `python` is unavailable. Quoting and Unicode path behavior should be validated natively on Windows before release.

## Select skills

```sh
python3 install.py --platform antigravity --scope project --skills agentix-knowledge --apply
```

Available skill names are `diminn-workflow`, `agentix-knowledge`, and `agentix-flowmap`.

## Verify

```sh
python3 agentix.py --version
python3 agentix.py knowledge-validate
python3 agentix.py flowmap status --root .
python3 agentix.py integration status --root .
python3 install.py --scope project --action status
python3 install.py --scope project --action validate
```

## Upgrade and backup

```sh
python3 install.py --scope project --action backup
python3 install.py --scope project --action upgrade --apply
```

The backup result includes a backup identifier. Restore with:

```sh
python3 install.py --scope project --action restore --backup-id <32-character-id> --apply
```

## Uninstall

Preview first:

```sh
python3 install.py --scope project --action uninstall
```

Apply:

```sh
python3 install.py --scope project --action uninstall --apply
```

The installer removes only manifest-owned files and does not intentionally delete unrelated skills.
