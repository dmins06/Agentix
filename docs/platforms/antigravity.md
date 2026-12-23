# Google Antigravity

## Status

Experimental. The local adapter and installer targets are implemented, but native Antigravity activation and live MCP attachment have not been tested in this release preparation.

## Install

```sh
python3 install.py --platform antigravity --scope project --action install
python3 install.py --platform antigravity --scope project --action install --apply
```

Project-level targets include `.agents/skills`; the compatibility adapter also describes `.gemini/config/skills` for the local probe. Do not assume both locations are discoverable without native verification.

## Verify

```sh
python3 agentix.py integration status --root .
python3 agentix.py knowledge-validate
```

Live skill discovery and tool invocation must be checked inside Antigravity.
