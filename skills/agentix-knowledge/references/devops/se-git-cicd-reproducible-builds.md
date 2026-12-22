---
{
  "id": "se-git-cicd-reproducible-builds",
  "title": "Git, CI/CD, and reproducible builds: commits, PR gates, lockfiles, and rollback",
  "domain": "devops",
  "subdomain": "Version control and delivery automation",
  "tags": [
    "git",
    "cicd",
    "github-actions",
    "reproducible-builds",
    "lockfiles",
    "rollback"
  ],
  "aliases": [
    "Conventional Commits workflow",
    "immutable container digest pinning",
    "CI secret scanning gates"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "se-python-ds-packaging",
    "se-testing-data-ml-systems",
    "command-line shell fundamentals"
  ],
  "related_entries": [
    "se-python-ds-packaging",
    "se-testing-data-ml-systems",
    "mlops-lifecycle-governance",
    "de-idempotent-etl"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Git Reference Documentation",
      "url": "https://git-scm.com/docs",
      "version": "Official docs snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents Git branching, atomic commits, tags, revert workflows, and bisect history inspection."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "GitHub Actions Documentation",
      "url": "https://docs.github.com/en/actions",
      "version": "Online snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Defines workflow triggers, isolated runner jobs, pinned action SHAs, secrets handling, and pull-request status checks."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library only (re, hashlib, pathlib); simulates commit lint, secret scan, lockfile digest check, and rollback selection."
  ],
  "verification_notes": "Git and GitHub Actions official docs verified HTTP 200 on 2026-12-22. Python validators for Conventional Commits, basic secret-pattern scanning, SHA-256 artifact/lockfile pinning, and safe rollback tag selection executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Git, CI/CD, and reproducible builds: commits, PR gates, lockfiles, and rollback

## Summary

Reliable engineering delivery pairs atomic Conventional Commits and protected pull-request gates with automated CI/CD checks (lint, unit tests, secret scanning), reproducible builds via lockfiles and immutable container digests, and pre-rehearsed rollback workflows.

## Definition

- **Atomic Conventional Commit**: A minimal, self-contained commit formatted as `<type>(<scope>): <summary>` (e.g., `feat(recsys): add BPR ranking loss`, `fix(etl): handle empty partition`), where each commit leaves tests green and can be reverted cleanly without unrelated fallout.
- **CI/CD pipeline**: Automated workflows (e.g., GitHub Actions) triggered on pull requests and branch pushes that run linting, typing, unit/contract tests, dependency audits, secret scans, and immutable artifact builds.
- **Reproducible build**: Building the same Git SHA produces byte-equivalent or hash-verified environments by pinning exact dependency versions (**lockfiles** with SHA-256 hashes) and immutable container base images (`image@sha256:<digest>`, never mutable `:latest` tags).

## Mechanism

A safe delivery lifecycle enforces **branch protection** on `main` requiring peer review plus green CI status checks before merging. Secret-scanning gates inspect staged diffs and CI history to block accidentally committed API keys, tokens, or private keys before they propagate. When a deployed release exhibits regressions (latency spike, error-rate jump, model-drift alert), **rollback workflows** restore the previous verified immutable artifact digest or run `git revert <bad-sha>` (preserving linear shared history instead of force-pushing).

Key operational principles:
- **Pin third-party CI actions** to full commit SHAs rather than moving tags (`@v4`) to reduce supply-chain tampering risk.
- **Least-privilege tokens**: grant `permissions: read-all` by default in CI workflows, elevating only on release jobs that truly publish artifacts.
- **Build once, promote everywhere**: promote the exact verified container digest from staging to production rather than rebuilding separately.

## When to use

- Collaborative repositories, production data/ML services, or regulated projects requiring auditable change history and repeatable builds.
- Any automated deployment pipeline where fast, low-risk rollbacks must work during incidents.

## When not to use

- Over-engineering multi-environment canary fleets for an internal throwaway prototype before basic unit tests and lockfiles exist.
- Using destructive history rewrites (`git push --force`) on shared integration branches instead of forward `git revert`.

## Implementation

The self-contained Python stdlib example implements lightweight CI gate checks: validating Conventional Commit subjects, scanning synthetic diffs for leaked secrets without storing real credentials, verifying SHA-256 lockfile/artifact integrity, and selecting the last known healthy release digest for rollback.

```python
import hashlib
import re

COMMIT_RE = re.compile(r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore)(\([a-z0-9_-]+\))?!?: .{5,72}$")
SECRET_PATTERNS = [
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key_hdr", re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----")),
    ("generic_token", re.compile(r"(?i)(api_key|secret_token)\s*=\s*['\"][A-Za-z0-9_-]{16,}['\"]")),
]


def check_commits(messages: list[str]) -> list[str]:
    return [m for m in messages if not COMMIT_RE.match(m)]


def scan_for_secrets(text: str) -> list[str]:
    return [name for name, pat in SECRET_PATTERNS if pat.search(text)]


def verify_lockfile_digest(content: bytes, expected_sha256: str) -> bool:
    return hashlib.sha256(content).hexdigest() == expected_sha256


def pick_rollback_release(history: list[dict[str, str]]) -> str:
    # Return the most recent release marked "healthy" prior to the failing active release
    for rel in reversed(history[:-1]):
        if rel["status"] == "healthy" and rel["digest"].startswith("sha256:"):
            return rel["digest"]
    raise RuntimeError("No healthy immutable rollback release found")


good_msgs = [
    "feat(api): add batch prediction endpoint",
    "fix(etl): guard against empty parquet chunk",
    "test(ranking): verify nDCG tie handling",
]
bad_msgs = ["wip", "Updated stuff quickly"]
assert check_commits(good_msgs) == []
assert len(check_commits(bad_msgs)) == 2

clean_diff = "LEARNING_RATE = 0.01\nTIMEOUT_SEC = 30\n"
# Synthetic placeholder pattern matching secret detector rule without real credentials
leaked_diff = 'api_key = "DEMO_PLACEHOLDER_TOKEN_12345"\n'
assert scan_for_secrets(clean_diff) == []
assert scan_for_secrets(leaked_diff) == ["generic_token"]

lock_bytes = b"numpy==2.5.1\nscipy==1.18.0\n"
expected_hash = hashlib.sha256(lock_bytes).hexdigest()
assert verify_lockfile_digest(lock_bytes, expected_hash)
assert not verify_lockfile_digest(lock_bytes + b"tampered\n", expected_hash)

releases = [
    {"ver": "1.0.0", "digest": "sha256:aaa111", "status": "healthy"},
    {"ver": "1.1.0", "digest": "sha256:bbb222", "status": "healthy"},
    {"ver": "1.2.0", "digest": "sha256:ccc333", "status": "failing"},
]
target = pick_rollback_release(releases)
assert target == "sha256:bbb222"

print(
    f"commits_ok=True, secrets_caught={len(scan_for_secrets(leaked_diff))}, "
    f"lockfile_verified=True, rollback_target={target}"
)
```

## Best practices

- Keep pull requests small and focused (< 300-400 changed lines where practical) so reviewers catch subtle logic or security flaws.
- Separate **dependency installation** (`pip install --require-hashes -r lock.txt`) from source-code layers in container builds to maximize layer caching and speed CI.
- Rehearse rollback commands periodically—an untested rollback procedure frequently fails during real incidents (e.g., irreversible database migrations).
- Automate dependency vulnerability alerts and pre-commit secret scanners locally *before* code ever reaches remote remotes.

## Common mistakes

- **Using mutable tags (`latest`, `main`, `v1`) for production images or dependencies**: Causes silent breakage when upstream publishes a breaking patch.
- **Committing credentials then deleting them in a follow-up commit**: Secrets remain permanently in Git history; rotate immediately and purge history properly.
- **Bundling unrelated refactors, formatting churn, and bug fixes in one commit**: Makes `git bisect` and selective `git revert` painful or impossible.
- **Running destructive schema migrations coupled to application deploys**: Blocks instant rollback of the previous container version (use expand-and-contract migrations).

## Evaluation and validation

- Audit CI pipelines on a sample intentionally broken PR (failing test, leaked dummy token pattern, bad commit format) to prove gates actually block merges.
- Test rebuilding an older release tag from its lockfile inside a clean runner to confirm reproducibility.
- Measure deployment lead time, change failure rate, and mean time to restore (MTTR) during rollback drills.

## Computational considerations

- Cache virtual environments, package wheels, and Docker layers keyed by lockfile hash so PR checks run in seconds to a couple of minutes.
- Run fast lint/unit jobs first (fail fast) before spinning up heavy integration or image-build runners.

## References

- [Git Reference Documentation](https://git-scm.com/docs) — snapshot; accessed 2026-12-22.
- [GitHub Actions Documentation](https://docs.github.com/en/actions) — snapshot; accessed 2026-12-22.

## Related entries

- `se-python-ds-packaging`
- `se-testing-data-ml-systems`
- `mlops-lifecycle-governance`
- `de-idempotent-etl`
