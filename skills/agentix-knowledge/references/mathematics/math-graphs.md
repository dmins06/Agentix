---
{
  "id": "math-graphs",
  "title": "Sets, combinatorics, graphs and dependency DAGs",
  "domain": "mathematics",
  "subdomain": "Discrete mathematics",
  "tags": [
    "sets",
    "combinatorics",
    "graphs",
    "dag",
    "traversal"
  ],
  "aliases": [
    "graph theory",
    "adjacency matrix",
    "BFS",
    "DFS",
    "topological order"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Real arithmetic and elementary functions"
  ],
  "related_entries": [
    "math-linear-maps",
    "de-idempotent-etl"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-20",
  "sources": [
    {
      "title": "Python set types \u2014 operations",
      "url": "https://docs.python.org/3.13/library/stdtypes.html#set-types-set-frozenset",
      "version": "3.13 documentation accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Set uniqueness, union, intersection and membership."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Python math \u2014 comb and perm",
      "url": "https://docs.python.org/3.13/library/math.html#math.comb",
      "version": "3.13 documentation accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Combinations without replacement and ordered permutations."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "SciPy sparse.csgraph \u2014 graph representations and routines",
      "url": "https://docs.scipy.org/doc/scipy-1.16.2/reference/sparse.csgraph.html",
      "version": "1.16.2",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Adjacency representation, traversal and connected components."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    },
    {
      "title": "Python graphlib \u2014 TopologicalSorter and CycleError",
      "url": "https://docs.python.org/3.13/library/graphlib.html",
      "version": "3.13 documentation accessed 2026-12-20",
      "accessed_at": "2026-12-20",
      "kind": "official-documentation",
      "claims": [
        "Predecessor mapping, topological ordering and cycle rejection."
      ],
      "reuse": "Original explanations and examples; no source text or figures reproduced. Consult original terms for further reuse."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1"
  ],
  "verification_notes": "Named source sections checked on 2026-12-20. The repository-authored Python example passed tests/numerical/test_foundation.py in the recorded environment. This is representative validation, not proof of every claim. Documentation and runtime versions differ; no compatibility matrix or end-to-end task claim.",
  "promotion_approval": "User Phase 2.3 brief explicitly requests a source-verified foundation in batches A\u2013G."
}
---

# Sets, combinatorics, graphs and dependency DAGs

## Summary

Sets describe distinct objects; relations connect pairs. Graphs encode these relationships for traversal, graph learning and pipeline scheduling. A dependency DAG admits an order that respects prerequisites; an arbitrary directed graph may not.

## Definition and notation

Let \(V\) be a finite vertex set and \(E\subseteq V\times V\) a directed edge relation; \(G=(V,E)\). Union includes elements in either set, intersection those in both, and difference those in the first but not the second. A relation need not be a function: one vertex may connect to many others. An equivalence relation is reflexive, symmetric and transitive; a partial order is reflexive, antisymmetric and transitive.

Let \(n\) be the number of available distinct objects and \(k\in\{0,\ldots,n\}\) the selected count. Factorial \(n!\) multiplies positive integers through \(n\), with \(0!=1\).

## Formula and mechanism

\[
\text{ordered selections}=\frac{n!}{(n-k)!},\qquad
\text{unordered selections}=\binom nk=\frac{n!}{k!(n-k)!}.
\]

These formulas assume no replacement. Counting with replacement is a different sample space.

For an unweighted simple graph, adjacency entry \(A_{ij}=1\) indicates edge \(i\to j\), otherwise zero. Undirected adjacency is symmetric. Dense storage costs order \(|V|^2\); adjacency lists suit sparse graphs. BFS uses a queue and explores hop layers, giving shortest unweighted path lengths; DFS uses a stack or recursion and follows paths deeply. A visited set prevents infinite cycling.

Undirected connectivity means every pair has a path. Directed strong connectivity requires mutual reachability; weak connectivity ignores edge direction. A DAG has no directed cycles and permits topological sorting. With adjacency lists, traversing all vertices and edges takes order \(|V|+|E|\).

## Applications and implementation

Dependencies govern ETL ordering; adjacency aggregates neighbors for graph-learning foundations. Graphlib takes **predecessors**, not outgoing neighbors. A DAG guarantees ordering possibilities, not task success or exactly-once execution.

```python
from collections import deque
from graphlib import TopologicalSorter, CycleError
from math import comb, perm
assert comb(5, 2) == 10 and perm(5, 2) == 20
edges = {'read': ['clean'], 'clean': ['train'], 'train': [], 'audit': []}
queue = deque(['read']); distance = {'read': 0}
while queue:
    node = queue.popleft()
    for neighbor in edges[node]:
        if neighbor not in distance:
            distance[neighbor] = distance[node]+1
            queue.append(neighbor)
assert distance == {'read': 0, 'clean': 1, 'train': 2}
assert 'audit' not in distance
order = list(TopologicalSorter({'read': set(), 'clean': {'read'},
                                'train': {'clean'}}).static_order())
assert order.index('read') < order.index('clean') < order.index('train')
try:
    list(TopologicalSorter({'a': {'b'}, 'b': {'a'}}).static_order())
except CycleError:
    pass
else:
    raise AssertionError('cycle accepted')
```

## Mistakes and limitations

Topological order is usually nonunique. BFS does not minimize weighted distance. Zero can mean absent edge in a dense SciPy representation; explicit zero-weight edges require careful sparse/masked encoding. A DFS recursion can exceed Python's recursion limit on large graphs.

## Evaluation and validation

Checks cover counting, directed reachability, an unreachable node, dependency ordering and cycle rejection. Graph neural network training, weighted shortest paths and distributed schedulers remain outside this entry.

## References

- [Python set types — operations](https://docs.python.org/3.13/library/stdtypes.html#set-types-set-frozenset) — 3.13 documentation accessed 2026-12-20; checked 2026-12-20. Set uniqueness, union, intersection and membership.
- [Python math — comb and perm](https://docs.python.org/3.13/library/math.html#math.comb) — 3.13 documentation accessed 2026-12-20; checked 2026-12-20. Combinations without replacement and ordered permutations.
- [SciPy sparse.csgraph — graph representations and routines](https://docs.scipy.org/doc/scipy-1.16.2/reference/sparse.csgraph.html) — 1.16.2; checked 2026-12-20. Adjacency representation, traversal and connected components.
- [Python graphlib — TopologicalSorter and CycleError](https://docs.python.org/3.13/library/graphlib.html) — 3.13 documentation accessed 2026-12-20; checked 2026-12-20. Predecessor mapping, topological ordering and cycle rejection.

## Related knowledge

`math-linear-maps`, `de-idempotent-etl`. Planned connections are tracked in the foundation coverage guide, not as unresolved IDs.
