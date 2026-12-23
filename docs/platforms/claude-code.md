# Claude Code

## Status

Compatibility contract only. Native live skill activation has not been tested.

## Install

```sh
python3 install.py --platform claude-code --scope project --action install
python3 install.py --platform claude-code --scope project --action install --apply
```

The installer describes `.claude/skills` as the target namespace. Native discovery, permission prompts and script execution must be verified inside Claude Code.

## Verify

```sh
python3 agentix.py knowledge-validate
python3 agentix.py flowmap status --root .
```
