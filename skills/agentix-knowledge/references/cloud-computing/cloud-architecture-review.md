---
{
  "id": "cloud-architecture-review",
  "title": "Cloud data architecture review dimensions",
  "domain": "cloud-computing",
  "subdomain": "Architecture review",
  "tags": [
    "cloud",
    "google-cloud",
    "architecture",
    "reliability",
    "cost"
  ],
  "aliases": [
    "cloud-based data architecture",
    "Well-Architected Framework"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Basic cloud services",
    "Workload requirements"
  ],
  "related_entries": [
    "de-idempotent-etl"
  ],
  "technology_versions": {
    "google-cloud-framework": [
      "accessed-2026-12-20"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "Google Cloud Well-Architected Framework",
      "url": "https://docs.cloud.google.com/architecture/framework",
      "version": "Unversioned page accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Six review pillars and maintaining architecture decision context."
      ],
      "reuse": "Reuse terms not assessed; original paraphrase only. Consult source terms before redistribution."
    }
  ],
  "environment": [
    "Cloud workload design review; unversioned conceptual guidance, no service/API compatibility claim"
  ],
  "verification_notes": "Substantive guidance checked against the cited accessible sources on 2026-12-20. Examples and suggested evaluation procedures have not been executed; no performance or task-correctness claim.",
  "promotion_approval": "The user explicitly requested verified representative seed entries in Phase 2 current execution scope."
}
---

# Cloud data architecture review dimensions

## Summary

Review a cloud data architecture across operations, security, reliability, performance, cost and sustainability. Capture decisions and workload requirements before selecting services.

## Mechanism

The Google Cloud framework organizes guidance into six pillars and cross-pillar perspectives. Its scope includes cloud-native, migrated, hybrid and multi-cloud workloads. Architecture documentation should explain use cases and retain decision context as designs evolve.

## When to use

Use these dimensions to structure a design review. They are not a deployment plan, compliance certification or proof that a particular service is suitable.

## Evaluation and validation

Suggested review artifact: a diagram plus unresolved requirements and evidence for each dimension. Validate service capabilities separately before implementation. No infrastructure was deployed, priced or load-tested. This note does not cover AWS/Azure-specific APIs or ML model monitoring.

## References

[Google Cloud framework](https://docs.cloud.google.com/architecture/framework). Guidance is unversioned; recheck for changes before application.
