# OpenAI Codex

## Status

Compatibility contract only. Native live skill activation has not been tested.

## Install

```sh
python3 install.py --platform codex --scope project --action install
python3 install.py --platform codex --scope project --action install --apply
```

The installer describes `.agents/skills` as the target namespace. Codex native discovery should be verified in the actual host before claiming support.

## Verify

```sh
python3 agentix.py knowledge-validate
python3 agentix.py flowmap status --root .
```
