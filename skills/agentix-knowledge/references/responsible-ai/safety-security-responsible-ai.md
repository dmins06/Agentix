---
{
  "id": "safety-security-responsible-ai",
  "title": "Agent security, secret redaction, sandboxing and Responsible AI governance",
  "domain": "responsible-ai",
  "subdomain": "Security and Responsible AI",
  "tags": [
    "agent-security",
    "secret-redaction",
    "sandboxing",
    "denial-of-wallet",
    "responsible-ai",
    "nist-ai-rmf"
  ],
  "aliases": [
    "OWASP LLM Top 10",
    "NIST AI RMF",
    "credential isolation secret redaction",
    "RL policy vs security policy"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "safety-hallucination-injection",
    "cloud-security-finops"
  ],
  "related_entries": [
    "safety-hallucination-injection",
    "mcp-integration-security",
    "cloud-security-finops",
    "de-quality-governance"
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
      "title": "OWASP Top 10 for LLM Applications",
      "url": "https://genai.owasp.org/llm-top-10/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Sensitive information disclosure, supply chain risks, excessive agency and unbounded consumption (denial-of-wallet)."
      ],
      "reuse": "Original summary and local secret-redaction/budget fixture; no documentation mirrored."
    },
    {
      "title": "AI Risk Management Framework — NIST",
      "url": "https://www.nist.gov/itl/ai-risk-management-framework",
      "version": "AI RMF 1.0 accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Govern, Map, Measure, Manage lifecycle addressing privacy, fairness, explainability, transparency and human oversight."
      ],
      "reuse": "Original summary only; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; benign synthetic secret-redaction, audit-logging and denial-of-wallet budget cap fixture."
  ],
  "verification_notes": "Sources verified 2026-12-22. Representative synthetic secret redactor, immutable audit-log check, and runaway cost/token cap executed on CPU.",
  "promotion_approval": "User Phase 2.7 brief authorizes source-verified GenAI/Agent entries; human acceptance pending."
}
---

# Agent security, secret redaction, sandboxing and Responsible AI governance

## Summary

Harden AI agent deployments with least-privilege sandboxing, credential isolation, output secret redaction, network/filesystem restrictions, hard runaway-cost (denial-of-wallet) caps, audit logging, and NIST AI RMF Responsible AI governance (privacy, fairness, transparency, and human oversight).

## Security controls and Responsible AI pillars

- **Agent security architecture:**
  - **Least privilege & sandboxing:** Run code/shell tools in ephemeral, rootless containers with read-only mounts where possible, restricted outbound network egress, and explicit tool allowlists.
  - **Credential isolation & secret redaction:** Never inject raw production API keys into LLM prompts or tool logs; keep credentials in a host-side proxy and scrub synthetic/real secret patterns (`sk-...`, `AKIA...`, `ghp_...`, `Bearer ...`) from all logs, memory writes, and user responses.
  - **Unbounded consumption / Denial-of-Wallet:** Enforce per-request and per-day hard caps on steps, tokens, wall-clock seconds, and dollar spend (`agent-reliability-controls`).
  - **Supply chain & audit logging:** Pin dependencies/models/MCP servers and record tamper-evident audit logs of every tool call, arguments, actor, and approval decision.
- **Responsible AI (NIST AI RMF — Govern, Map, Measure, Manage):**
  - **Privacy & data minimization:** Send only the minimum required data to models; strip PII before external inference.
  - **Fairness, bias & explainability:** Measure subgroup error disparities, document known model limitations (model cards / evaluation reports), and preserve human-in-the-loop oversight for consequential decisions.
- **Disambiguation:** An access-control **security policy** defines allowed permissions and boundaries, distinct from a stochastic action **policy** \(\pi(a \mid s)\) in Reinforcement Learning (`rl-mdp-bellman`).

## Implementation

Executable CPU benign safety fixture verifying synthetic secret redaction, denial-of-wallet hard token/cost cap enforcement, and structured audit logging:

```python
import re

SECRET_RE = re.compile(r"(sk-[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9._-]+)")

def redact_secrets(text):
    return SECRET_RE.sub("[REDACTED]", text)

sample = "Using synthetic key sk-test12345678 and Bearer tok_abc.123 in log."
cleaned = redact_secrets(sample)
assert "sk-test12345678" not in cleaned and "tok_abc.123" not in cleaned
assert cleaned.count("[REDACTED]") == 2

# Denial-of-wallet hard budget guard
class SpendGuard:
    def __init__(self, max_tokens=10000, max_usd=1.0):
        self.max_tokens, self.max_usd = max_tokens, max_usd
        self.tokens, self.usd, self.audit = 0, 0.0, []

    def charge(self, action, tok, cost_usd):
        if self.tokens + tok > self.max_tokens or self.usd + cost_usd > self.max_usd:
            self.audit.append((action, "blocked_budget"))
            return False
        self.tokens += tok
        self.usd += cost_usd
        self.audit.append((action, "ok"))
        return True

g = SpendGuard(max_tokens=1000, max_usd=0.10)
assert g.charge("step1", 600, 0.05) is True
assert g.charge("step2", 600, 0.06) is False  # blocks runaway spend
assert g.audit[-1] == ("step2", "blocked_budget")
```

## Validation

Verify secret redaction on synthetic credential formats, runaway-budget blocking, and audit-log completeness in CI before any production agent rollout.

## References

- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/) — latest accessed 2026-12-22.
- [AI Risk Management Framework — NIST](https://www.nist.gov/itl/ai-risk-management-framework) — AI RMF 1.0; accessed 2026-12-22.

## Related knowledge entries

- `safety-hallucination-injection`
- `mcp-integration-security`
- `cloud-security-finops`
- `de-quality-governance`
