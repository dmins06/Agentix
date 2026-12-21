---
{
  "id": "ds-coordination-consensus",
  "title": "Distributed coordination, Raft consensus, leases, fencing tokens and logical clocks",
  "domain": "big-data",
  "subdomain": "Distributed systems",
  "tags": [
    "consensus",
    "raft",
    "leader-election",
    "distributed-locks",
    "logical-clocks",
    "split-brain"
  ],
  "aliases": [
    "Raft and Paxos",
    "fencing tokens lease locks",
    "Lamport timestamps",
    "ZooKeeper coordination"
  ],
  "difficulty": "advanced",
  "prerequisites": [
    "ds-foundations-consistency"
  ],
  "related_entries": [
    "ds-foundations-consistency",
    "ds-distributed-transactions",
    "bd-apache-kafka"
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
        "Leader election with monotonic terms, majority quorum voting, log replication and split-brain prevention."
      ],
      "reuse": "Original summary and local fencing-token/Lamport-clock simulation; no paper redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; deterministic Lamport clock and lease fencing-token split-brain prevention simulation."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative Lamport logical clock causality and monotonic fencing-token rejection of a stale GC-paused lock holder executed on CPU (simplified simulation).",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Distributed coordination, Raft consensus, leases, fencing tokens and logical clocks

## Summary

Solve leader election and split-brain hazards using majority-quorum consensus (Raft/Paxos/ZooKeeper/etcd), protect shared resources under distributed leases with monotonic **fencing tokens**, and track causal ordering with Lamport logical clocks instead of relying on skewed physical wall clocks.

## Definition and mechanism

- **Consensus (Raft & Paxos):** Allows \(2f + 1\) nodes to agree on a single ordered log of state transitions while tolerating up to \(f\) crash failures (e.g., 3 nodes tolerate 1 failure; 5 nodes tolerate 2). Raft decomposes consensus into **Leader Election** (monotonic terms + majority votes), **Log Replication** (entries commit once replicated to a majority), and **Safety** (only nodes with up-to-date logs can win election).
- **Split-brain & Distributed Locks / Leases:** A TTL lease alone is **unsafe** for correctness: if Worker A acquires a lease, pauses for 30s (GC stop-the-world or network stall), and wakes up after Worker B acquired a new lease, both think they hold the lock! **Fix:** The lock service (etcd/ZooKeeper/Raft) issues a strictly increasing **fencing token** (`token = 33`, then `34`), and the storage server rejects any write carrying a token lower than the highest seen token.
- **Logical clocks & clock skew:** Physical NTP clocks drift and can jump backward (monotonic clocks only measure local elapsed time, not cross-node order). **Lamport timestamps** maintain a counter \(L\): increment on every local event, send \(L\) with messages, and set \(L = \max(L, L_{\text{msg}}) + 1\) on receive — guaranteeing \(a \to b \implies L(a) < L(b)\).

## Implementation

Executable CPU **simulation** (simplified local model; not a full Raft network implementation) verifying Lamport clock causal ordering and monotonic fencing tokens blocking a stale paused worker from corrupting storage:

```python
# 1. Monotonic fencing token blocks split-brain write from a stale paused worker
class FencedStorage:
    def __init__(self):
        self.highest_token = 0
        self.value = None

    def write(self, token, val):
        if token < self.highest_token:
            return False  # reject stale lock holder
        self.highest_token = token
        self.value = val
        return True

store = FencedStorage()
token_a, token_b = 33, 34  # A gets lease 33, pauses; lease expires; B gets lease 34
assert store.write(token_b, "from_B") is True
assert store.write(token_a, "stale_A") is False  # split-brain prevented!
assert store.value == "from_B"

# 2. Lamport logical clocks across two nodes
la, lb = 0, 0
la += 1                    # A local event (L=1)
msg_ts = la                # A sends message to B
lb = max(lb, msg_ts) + 1   # B receives (L=2)
assert msg_ts < lb
```

## Best practices, common mistakes and troubleshooting

- **Using Redis single-node `SET NX EX` for critical correctness locks without fencing:** Unsafe across GC pauses and async failover; use Raft/etcd/ZooKeeper leases with storage-enforced fencing tokens or database transactions.
- **Even-sized consensus clusters (e.g., 2 or 4 nodes):** A 4-node Raft cluster still tolerates only 1 failure (same as 3 nodes) while increasing write quorum from 2 to 3; always deploy odd cluster sizes (3 or 5).

## Validation

Inject lease-expiry delays and network partitions in staging to verify stale workers are rejected cleanly by fencing tokens.

## References

- [In Search of an Understandable Consensus Algorithm (Raft)](https://raft.github.io/raft.pdf) — USENIX ATC 2014; accessed 2026-12-21.

## Related knowledge entries

- `ds-foundations-consistency`
- `ds-distributed-transactions`
- `bd-apache-kafka`
