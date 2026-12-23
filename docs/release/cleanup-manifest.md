# Release cleanup manifest

Date: 2026-12-23

## Retain

- Runtime: `agentix.py`, `install.py`, `VERSION`, `integration/`, `skills/`, requirements manifests
- Documentation: `README.md`, `docs/`, `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md`
- Tests: `tests/` except private or synthetic fixtures that are not approved for redistribution
- Brand: `assets/logo.svg`, `assets/logo-dark.svg`, `assets/icon.svg`, `assets/logo.png`, `assets/banner.svg`, `assets/banner.png`, `assets/BRAND.md`
- Research evidence: protocol, attempt ledger, paired/calibration/held-out records, manifests, statistical scripts, audit reports and reproducibility guides
- Git and project state: existing `.agentix/` user/project files unless a specific private field is excluded by release allowlisting

## Exclude from public release archives

- `.agentix/memory/`
- `.git/`, `.venv-ml/`, `.venv/`, caches and bytecode
- private transcripts and private session memory
- hidden benchmark answers and private acceptance data
- machine-specific paths and local absolute paths
- raw private telemetry and sensitive benchmark records
- development-only scratch data not required for reproducibility

## Proposed deletion

No existing user artifact is deleted by this manifest. Deletion requires separate owner approval.

## Research preservation

Preserve the private/archive copy and frozen evidence; do not mark Phase 6.4 complete. Public packaging may contain only the approved, sanitized research summary and reproducible public methodology.
