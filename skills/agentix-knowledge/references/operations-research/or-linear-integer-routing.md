---
{
  "id": "or-linear-integer-routing",
  "title": "Operations research: linear programming, duality, assignment, and routing heuristics",
  "domain": "operations-research",
  "subdomain": "Mathematical optimization and routing",
  "tags": [
    "operations-research",
    "linear-programming",
    "duality",
    "assignment-problem",
    "tsp",
    "2-opt"
  ],
  "aliases": [
    "HiGHS LP solver",
    "Hungarian assignment algorithm",
    "vehicle routing heuristics"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "math-constrained-optimization",
    "linear algebra and convex sets",
    "basic algorithmic complexity"
  ],
  "related_entries": [
    "math-constrained-optimization",
    "geospatial-crs-spatial-analysis",
    "robotics-state-estimation-control",
    "rl-mdp-bellman"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Optimization and root finding (scipy.optimize) — SciPy Reference",
      "url": "https://docs.scipy.org/doc/scipy/reference/optimize.html",
      "version": "SciPy reference snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents linprog using the HiGHS simplex/interior-point solver (including dual marginals/shadow prices) and linear_sum_assignment for optimal bipartite matching."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Google OR-Tools Documentation",
      "url": "https://developers.google.com/optimization",
      "version": "Online snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Provides conceptual reference for MIP/CP-SAT combinatorial solvers and Vehicle Routing Problem (VRP) modeling (external package not installed here)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1 and SciPy 1.18.0 (HiGHS LP and Hungarian assignment); Google OR-Tools referenced conceptually only."
  ],
  "verification_notes": "Both official documentation URLs verified HTTP 200 on 2026-12-22. SciPy HiGHS LP with shadow-price sensitivity check, linear_sum_assignment, and deterministic 2-opt TSP tour improvement executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Operations research: linear programming, duality, assignment, and routing heuristics

## Summary

Operations research formulates resource allocation, scheduling, assignment, and routing decisions as constrained optimization models, solving continuous linear programs with duality and shadow prices via HiGHS, exact bipartite matching via the Hungarian algorithm, and combinatorial TSP/VRP instances via branch-and-bound MIP concepts or 2-opt local search heuristics.

## Definition

A **Linear Program (LP)** optimizes a linear objective over a convex polyhedron defined by linear equality and inequality constraints:

$$\min_{x \in \mathbb{R}^n} \; c^\top x \quad \text{subject to} \quad A_{\mathrm{ub}} x \le b_{\mathrm{ub}}, \quad A_{\mathrm{eq}} x = b_{\mathrm{eq}}, \quad l \le x \le u$$

Adding integrality requirements ($x_j \in \mathbb{Z}$ or $\{0, 1\}$) yields a **Mixed-Integer Program (MIP)**, essential for discrete choices like opening a warehouse or assigning a vehicle edge. **Combinatorial routing problems** (Traveling Salesman Problem, **TSP**, and Vehicle Routing Problem, **VRP**) seek minimum-cost tours visiting nodes subject to capacity, time-window, and subtour-elimination constraints.

## Mathematical foundations

- **LP Duality and shadow prices**: For primal LP $\min \{c^\top x : Ax \ge b, x \ge 0\}$, the dual is $\max \{b^\top y : A^\top y \le c, y \ge 0\}$. By **strong duality**, if both are feasible, $c^\top x^* = b^\top y^*$. Each dual variable $y_i^*$ is the **shadow price** (marginal change in optimal objective per unit relaxation of constraint $i$ within the valid basis range). Complementary slackness enforces $y_i^*(a_i^\top x^* - b_i) = 0$: non-binding constraints have zero shadow price.
- **Branch-and-bound (MIP concept)**: Relaxes integrality to solve a fast LP bound; branches on a fractional variable ($x_j \le \lfloor x_j^* \rfloor$ vs $x_j \ge \lceil x_j^* \rceil$), pruning subtrees whose LP relaxation bound cannot improve the best known integer incumbent.
- **Assignment problem**: Minimizes $\sum_{i,j} C_{ij} X_{ij}$ subject to row/column sums equal to $1$ and $X_{ij} \in \{0, 1\}$. Because the constraint matrix is **totally unimodular**, the LP relaxation automatically yields integer solutions; `scipy.optimize.linear_sum_assignment` solves it in $O(n^3)$ via a modified Jonker-Volgenant algorithm.
- **2-opt local search heuristic (TSP)**: Given tour $\pi = (v_0, v_1, \dots, v_{n-1}, v_0)$, repeatedly reverse segment $(v_i, \dots, v_j)$ whenever replacing edges $(v_{i-1}, v_i)$ and $(v_j, v_{j+1})$ with $(v_{i-1}, v_j)$ and $(v_i, v_{j+1})$ strictly decreases total distance: $\Delta = d(v_{i-1}, v_j) + d(v_i, v_{j+1}) - d(v_{i-1}, v_i) - d(v_j, v_{j+1}) < 0$.

## Mechanism

Modern LP solvers such as **HiGHS** (bundled inside `scipy.optimize.linprog`) combine revised simplex (returning exact vertex bases and dual shadow prices) with interior-point methods for large sparse problems. For NP-hard routing and scheduling at industrial scale, specialized toolkits like Google **OR-Tools** (CP-SAT and VRP routing engine, referenced conceptually and not installed here) pair exact branch-and-cut bounds with **metaheuristics** such as simulated annealing, tabu search, adaptive large neighborhood search (ALNS), and genetic algorithms to discover near-optimal feasible plans under strict runtime budgets.

## When to use

- Resource allocation, blending, workforce rostering, or network flow problems with clear linear constraints and objectives.
- One-to-one matching tasks (courier-to-order, tracking-box association, job-to-machine) via `linear_sum_assignment`.
- Real-time route refinement via nearest-neighbor construction followed by 2-opt or metaheuristics when exact MIP solving exceeds latency SLAs.

## When not to use

- Objectives are sharply nonlinear, non-convex, or rely on noisy unquantified preferences without surrogate modeling.
- Hard constraints conflict and cause infeasibility without slack penalties (always model soft constraints with explicit penalty variables when operational fallbacks are needed).
- Calling pure heuristics without measuring the optimality gap against a valid LP/MIP lower bound on representative benchmark instances.

## Implementation

The CPU-only script solves (1) a two-product production LP with HiGHS and verifies shadow-price accuracy via a small RHS perturbation, (2) a 4x4 worker-task assignment via `linear_sum_assignment`, and (3) a deterministic Euclidean TSP improved by 2-opt local search from a greedy tour.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

# 1. Production LP (maximize 40*x1 + 30*x2 -> minimize -40*x1 - 30*x2)
# Machine A: 2*x1 + 1*x2 <= 100, Labor B: 1*x1 + 2*x2 <= 80, x1, x2 >= 0
c = np.array([-40.0, -30.0])
a_ub = np.array([[2.0, 1.0], [1.0, 2.0]])
b_ub = np.array([100.0, 80.0])
res = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=(0, None), method="highs")
assert res.success
res_plus = linprog(c, A_ub=a_ub, b_ub=b_ub + np.array([1.0, 0.0]), bounds=(0, None), method="highs")
marginals = res.ineqlin.marginals  # d(min_obj)/d(b_ub)
actual_delta = res_plus.fun - res.fun
assert np.isclose(actual_delta, marginals[0], atol=1e-6)

# 2. Optimal 1-to-1 assignment (cost matrix)
cost_mat = np.array([
    [9.0, 2.0, 7.0, 8.0],
    [6.0, 4.0, 3.0, 7.0],
    [5.0, 8.0, 1.0, 8.0],
    [7.0, 6.0, 9.0, 4.0],
])
row_ind, col_ind = linear_sum_assignment(cost_mat)
assign_cost = float(cost_mat[row_ind, col_ind].sum())
assert np.isclose(assign_cost, 13.0)

# 3. Euclidean TSP improved with 2-opt
rng = np.random.default_rng(42)
coords = rng.uniform(0.0, 10.0, size=(12, 2))
dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


def tour_length(tour: list[int], d: np.ndarray) -> float:
    return float(sum(d[tour[i], tour[(i + 1) % len(tour)]] for i in range(len(tour))))


def two_opt(tour: list[int], d: np.ndarray) -> list[int]:
    best = tour[:]
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = best[i - 1], best[i]
                c_node, d_node = best[j], best[(j + 1) % n]
                delta = (d[a, c_node] + d[b, d_node]) - (d[a, b] + d[c_node, d_node])
                if delta < -1e-9:
                    best[i : j + 1] = reversed(best[i : j + 1])
                    improved = True
    return best


init_tour = list(range(len(coords)))
len_init = tour_length(init_tour, dist)
opt_tour = two_opt(init_tour, dist)
len_opt = tour_length(opt_tour, dist)
assert len_opt < len_init * 0.7

print(
    f"LP_profit={-res.fun:.1f}, shadow_A={-marginals[0]:.2f}, "
    f"assign_cost={assign_cost:.1f}, TSP_init={len_init:.2f}->2opt={len_opt:.2f}"
)
```

## Best practices

- Scale constraint coefficients and RHS values to roughly $O(1)$-$O(10^3)$ to prevent numerical ill-conditioning in simplex/interior-point solvers.
- Formulate diagnostics for infeasibility: report irreducible infeasible subsets (IIS) or add penalized slack variables on operational constraints.
- Always benchmark routing heuristics against an exact small-instance solver or valid lower bound (e.g., Held-Karp or 1-tree bound) to verify gap quality.
- Log solver termination status, wall-clock time, and optimality gap (`mip_gap`) alongside every production solution.

## Common mistakes

- **Using shadow prices beyond basis validity**: Dual marginals hold only for infinitesimal/local RHS perturbations; large capacity additions can activate a different binding constraint.
- **Unrestricted rounding of LP relaxations**: Rounding fractional MIP variables blindly frequently violates capacity or conservation constraints.
- **Forgetting subtour elimination in TSP/VRP**: Degree constraints alone allow disconnected loops instead of one tour visiting all stops.
- **Ignoring unit mismatches**: Mixing minutes, hours, and kilometers inside a single cost vector skews optimal plans silently.

## Evaluation and validation

- Assert feasibility of every returned solution independently of the solver: verify $A_{\mathrm{ub}}x \le b_{\mathrm{ub}} + \epsilon$, bounds, and integrality/permutation constraints.
- Run sensitivity sweeps across demand, travel-time, and cost perturbations to check plan stability (robustness vs brittle corner solutions).
- Compare heuristic tours across multiple random restarts or starting constructions (e.g., nearest neighbor vs Clarke-Wright savings).

## Computational considerations

- HiGHS solves LPs with tens of thousands of variables/constraints in milliseconds to seconds using sparse matrix representations (`scipy.sparse.csc_matrix`).
- Worst-case 2-opt convergence can be exponential on pathological instances, though in practice each pass scans $O(n^2)$ edge pairs and converges rapidly for $n \le 500$; restrict candidate swaps to $k$-nearest neighbors for large graphs.
- MIP solve times can vary wildly across formulations; tighter valid inequalities and symmetry-breaking constraints dramatically reduce branch-and-bound trees.

## References

- [Optimization and root finding (scipy.optimize) — SciPy Reference](https://docs.scipy.org/doc/scipy/reference/optimize.html) — snapshot; accessed 2026-12-22.
- [Google OR-Tools Documentation](https://developers.google.com/optimization) — snapshot; accessed 2026-12-22.

## Related entries

- `math-constrained-optimization`
- `geospatial-crs-spatial-analysis`
- `robotics-state-estimation-control`
- `rl-mdp-bellman`
