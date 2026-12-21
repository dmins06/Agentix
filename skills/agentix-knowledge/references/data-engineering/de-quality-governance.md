---
{
  "id": "de-quality-governance",
  "title": "Data quality assertions, profiling, lineage, observability and privacy",
  "domain": "data-engineering",
  "subdomain": "Data quality and governance",
  "tags": [
    "data-quality",
    "data-lineage",
    "data-observability",
    "dbt-tests",
    "great-expectations",
    "privacy"
  ],
  "aliases": [
    "completeness accuracy freshness",
    "data quality checks",
    "metadata catalogs and lineage",
    "PII retention governance"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "de-foundations-architecture",
    "stats-descriptive"
  ],
  "related_entries": [
    "de-foundations-architecture",
    "de-orchestration-dags",
    "stats-descriptive",
    "cloud-security-finops"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Add data tests to your DAG — dbt Developer Hub",
      "url": "https://docs.getdbt.com/docs/build/data-tests",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Generic data quality assertions (unique, not_null, accepted_values, relationships) and custom singular tests integrated into transformation pipelines."
      ],
      "reuse": "Original summary and local quality-gate fixture; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local data quality assertion report and PII masking."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative 6-dimension data quality gate (completeness, uniqueness, validity, consistency, referential integrity, freshness) and salted PII hashing executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Data quality assertions, profiling, lineage, observability and privacy

## Summary

Embed automated data quality gates across six core dimensions—completeness, accuracy, consistency, validity, uniqueness, and timeliness/freshness—backed by profiling, column-level lineage, observability alerts, and privacy-by-design retention and PII controls.

## Definition and mechanism

- **Six core data quality dimensions:**
  1. **Completeness:** Required columns are non-null and expected row counts are present.
  2. **Uniqueness:** Primary/grain keys have zero duplicates.
  3. **Validity:** Values satisfy domain types, ranges, regexes, and allowed enumerations.
  4. **Consistency:** Cross-column invariants hold (e.g., `ship_date >= order_date`, `net == gross - discount`).
  5. **Accuracy / Referential Integrity:** Foreign keys resolve to valid parent records and reconcile with source-of-truth totals.
  6. **Timeliness / Freshness:** Max event/load timestamp meets the agreed SLA lag.
- **Tooling patterns:** **dbt tests** assert `unique`, `not_null`, `accepted_values`, `relationships`, and custom SQL invariants directly in the warehouse DAG. **Great Expectations** models reusable Expectation Suites and generates data-quality validation reports at Python/Spark boundaries.
- **Lineage, catalogs & observability:** Metadata catalogs (DataHub, OpenMetadata, Unity Catalog, Dataplex) track table ownership, schemas, and column-level lineage for upstream root-cause analysis and downstream blast-radius assessment. Data observability monitors volume, freshness, schema drift, and distribution shifts continuously.
- **Privacy & retention:** Classify PII columns at ingestion, apply RBAC/column masking or irreversible tokenization before analytics layers, and enforce automated TTL/retention deletion policies for compliance (GDPR/CCPA).

## Guarantees, assumptions and trade-offs

- **Warn vs Fail (Circuit Breaker):** Fail the pipeline (block promotion to Gold) on primary-key duplication, schema breakage, or severe volume drops; emit warnings on mild statistical distribution drift to avoid alert fatigue.
- **Write-Audit-Publish (WAP):** Write to a staging table/branch, run quality assertions, and atomically swap/publish to production only if all blocking checks pass.

## Implementation

Executable CPU example implementing a structured data quality gate checking completeness, uniqueness, validity, cross-column consistency, referential integrity, freshness, and PII email redaction:

```python
import hashlib

def run_quality_gate(rows, valid_stores, max_allowed_lag_min=30):
    ids = [r["id"] for r in rows]
    report = {
        "completeness_ok": all(r.get("id") is not None and r.get("price") is not None for r in rows),
        "uniqueness_ok": len(ids) == len(set(ids)),
        "validity_ok": all(isinstance(r.get("price"), (int, float)) and r["price"] > 0 for r in rows),
        "consistency_ok": all(r["net"] <= r["gross"] for r in rows),
        "referential_ok": all(r["store_id"] in valid_stores for r in rows),
        "freshness_ok": all(r["lag_min"] <= max_allowed_lag_min for r in rows),
    }
    report["passed"] = all(report.values())
    return report

good = [{"id": 1, "price": 12.0, "gross": 12.0, "net": 10.0, "store_id": "S1", "lag_min": 5}]
bad = [{"id": 1, "price": -3.0, "gross": 10.0, "net": 15.0, "store_id": "UNKNOWN", "lag_min": 90},
       {"id": 1, "price": 5.0, "gross": 5.0, "net": 5.0, "store_id": "S1", "lag_min": 10}]
assert run_quality_gate(good, {"S1"})["passed"] is True
bad_rep = run_quality_gate(bad, {"S1"})
assert bad_rep["passed"] is False
assert not any(bad_rep[k] for k in ["uniqueness_ok", "validity_ok", "consistency_ok", "referential_ok", "freshness_ok"])

# Deterministic salted pseudonymization (never expose raw email in Gold)
def pseudonymize(email, salt):
    return hashlib.sha256(f"{salt}:{email.strip().lower()}".encode()).hexdigest()[:16]

assert pseudonymize("User@Example.com", "k1") == pseudonymize("user@example.com ", "k1")
assert pseudonymize("user@example.com", "k1") != pseudonymize("user@example.com", "k2")
```

## Best practices, common mistakes and troubleshooting

- **Testing after publishing to dashboards:** Always validate in staging (Write-Audit-Publish) so broken data never reaches executive BI or ML training jobs.
- **Unsalted SHA-256 of emails/phone numbers:** Vulnerable to rainbow-table reversal; use a managed secret salt/HMAC key or dedicated tokenization service.

## Validation

Verify every blocking quality rule with both passing and intentionally failing synthetic fixtures, and audit lineage coverage for all Gold tables.

## References

- [Add data tests to your DAG — dbt Developer Hub](https://docs.getdbt.com/docs/build/data-tests) — latest accessed 2026-12-21.

## Related knowledge entries

- `de-foundations-architecture`
- `de-orchestration-dags`
- `stats-descriptive`
- `cloud-security-finops`
