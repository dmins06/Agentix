---
{
  "id": "ds-foundations-consistency",
  "title": "Distributed systems consistency, replication, quorums, CAP and PACELC",
  "domain": "big-data",
  "subdomain": "Distributed systems",
  "tags": [
    "distributed-systems",
    "cap-theorem",
    "pacelc",
    "consistency",
    "replication",
    "quorums"
  ],
  "aliases": [
    "CAP theorem",
    "linearizability vs serializability",
    "quorum reads and writes",
    "version vectors replication lag"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "db-transactions-concurrency"
  ],
  "related_entries": [
    "db-transactions-concurrency",
    "ds-coordination-consensus",
    "db-engine-selection"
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
      "title": "In Search of an Understandable Consensus Algorithm (Raft)",
      "url": "https://raft.github.io/raft.pdf",
      "version": "USENIX ATC 2014",
      "accessed_at": "2026-12-21",
      "kind": "peer-reviewed-research",
      "claims": [
        "Majority quorum intersection, partial failure tolerance and linearizable replicated state-machine consistency."
      ],
      "reuse": "Original summary and local quorum simulation; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; simplified deterministic quorum read/write and version-vector conflict simulation."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative strict quorum (W + R > N) overlap and version-vector concurrent conflict detection simulation executed on CPU; does not prove linearizability under full network partitions.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Distributed systems consistency, replication, quorums, CAP and PACELC

## Summary

Design distributed data systems for partial failures and network partitions by distinguishing consistency models (linearizability, causal, read-your-writes, eventual), applying CAP and PACELC accurately, and understanding replication lag, quorums (\(W + R > N\)), and version-vector conflict resolution.

## Definition and mechanism

- **Partial failures & network partitions:** Unlike single-node crashes, distributed nodes fail independently and messages can be arbitrarily delayed, duplicated, or dropped; a node cannot reliably tell whether a silent peer is dead or merely partitioned.
- **Consistency models:**
  - **Linearizability (strong consistency):** Single-object recency guarantee — once a write completes, every subsequent read sees that value or a newer one.
  - **Serializability:** Multi-object transaction isolation guarantee (`db-transactions-concurrency`); linearizability + serializability = strict serializability.
  - **Causal consistency / Read-your-writes:** Preserves cause-and-effect order and guarantees a user sees their own recent writes (e.g., routing a user's post-write reads to the leader).
  - **Eventual consistency:** Replicas converge if writes stop, with no bound on stale-read windows.
- **CAP & PACELC (avoid oversimplification):** Network **Partitions (P)** are unavoidable in real networks, so CAP does **not** mean "pick 2 of 3" — it means *during a partition*, a system must trade off **Linearizable Consistency (C)** vs **100% Availability (A)** on partitioned nodes. **PACELC** adds the crucial normal-operation trade-off: **Else (E)** when there is no partition, choose between **Latency (L)** and **Consistency (C)**.
- **Replication & Quorums:** Leader-based replication (async = fast writes + replication lag/data-loss risk; sync = higher latency). Leaderless replication (Dynamo/Cassandra) writes to \(W\) and reads from \(R\) out of \(N\) replicas; \(W + R > N\) guarantees overlap with at least one up-to-date node under normal operation (though sloppy quorums or concurrent writes still require **version vectors** and conflict resolution, not naive wall-clock Last-Write-Wins!).

## Implementation

Executable CPU **simulation** (simplified model; does not prove formal linearizability under Byzantine or arbitrary partition faults) verifying strict quorum overlap \(W + R > N\) and version-vector concurrent conflict detection:

```python
# Simplified N=3 quorum simulation (W=2, R=2 -> W + R = 4 > 3 guarantees overlap)
replicas = [{"val": "v0", "ver": 0} for _ in range(3)]

def quorum_write(val, ver, target_nodes):
    assert len(target_nodes) >= 2  # W=2
    for i in target_nodes:
        if ver >= replicas[i]["ver"]:
            replicas[i] = {"val": val, "ver": ver}

def quorum_read(read_nodes):
    assert len(read_nodes) >= 2  # R=2
    return max((replicas[i] for i in read_nodes), key=lambda r: r["ver"])

quorum_write("v1", 1, [0, 1])  # replica 2 lags behind at v0
# Any 2-node read subset ([0,2], [1,2], or [0,1]) must intersect {0,1} and return v1
for subset in ([0, 2], [1, 2], [0, 1]):
    assert quorum_read(subset)["val"] == "v1"

# Version vector dominance vs concurrent conflict
def dominates(a, b):
    return all(a.get(k, 0) >= b.get(k, 0) for k in set(a) | set(b)) and a != b

vv1, vv2 = {"n1": 2, "n2": 0}, {"n1": 1, "n2": 1}
assert not dominates(vv1, vv2) and not dominates(vv2, vv1)  # concurrent conflict detected!
assert dominates({"n1": 2, "n2": 1}, vv1)
```

## Best practices, common mistakes and troubleshooting

- **Wall-clock Last-Write-Wins (LWW):** Unsynchronized clocks silently drop newer writes when one server's clock runs ahead; use logical clocks/version vectors or consensus.
- **Treating `W + R > N` as automatic linearizability:** Concurrent writes, read-repair races, or sloppy quorums can still return stale reads unless strict quorum rules and linearizable reads are enforced.

## Validation

Test replication-lag read-your-writes paths and concurrent-write conflict handling explicitly in fault-injected integration tests.

## References

- [In Search of an Understandable Consensus Algorithm (Raft)](https://raft.github.io/raft.pdf) — USENIX ATC 2014; accessed 2026-12-21.

## Related knowledge entries

- `db-transactions-concurrency`
- `ds-coordination-consensus`
- `db-engine-selection`
