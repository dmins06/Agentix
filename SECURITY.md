# Security Policy

## Supported versions

`v1.0.0-rc.1` is the only current release candidate. Stable support begins only after the owner approves a public release.

## Reporting vulnerabilities

Do not disclose security vulnerabilities, credentials or private data in public issues or pull requests. GitHub private vulnerability reporting is not currently enabled for this repository.

Until the repository owner enables private reporting or verifies another confidential channel, report vulnerability details only through an owner-approved private channel. The repository cannot safely advertise a reporting address that has not been verified.

## Security boundaries

- Agentix runs local Python commands and does not require a cloud service or paid API.
- The core runtime uses the Python standard library and Git for repository-aware operations.
- MCP support is optional and is not required by the core framework.
- Installer writes are preview-first and record owned-file digests.
- Existing files are not overwritten without explicit conflict approval.
- Unrelated skills and shell startup configuration are not modified.

## Local memory and secrets

Checkpoints, session memory and handoffs may contain project-derived text. Keep them private by default. Do not place credentials, access tokens or private transcripts in checkpoints, logs or benchmark records.

Potential secret-bearing locations include:

- `.agentix/memory/sessions/`
- `.agentix/memory/archive/`
- `.agentix/memory/checkpoints/`
- `.agentix-install/`
- raw transcripts and private benchmark telemetry

Local memory and private research artifacts must be excluded from public release archives.

## Dependency and platform risks

Optional numerical and ML dependencies are user-managed. Native Windows, macOS and AI-agent integration behavior must be verified on the target platform. Live platform tests are not implied by mocked paths or CI configuration.
