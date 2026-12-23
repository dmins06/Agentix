# Gemini CLI

## Status

Compatibility contract only. Native live skill activation has not been tested.

## Install

```sh
python3 install.py --platform gemini-cli --scope project --action install
python3 install.py --platform gemini-cli --scope project --action install --apply
```

The installer describes `.gemini/skills` as the target namespace. Verify discovery and script permissions inside Gemini CLI rather than assuming the directory convention.

## Verify

```sh
python3 agentix.py knowledge-validate
python3 agentix.py flowmap status --root .
```
