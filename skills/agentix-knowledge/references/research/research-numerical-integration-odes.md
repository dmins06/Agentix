---
{
  "id": "research-numerical-integration-odes",
  "title": "Numerical quadrature, splines, optimization and ODE solvers",
  "domain": "research",
  "subdomain": "Numerical analysis",
  "tags": [
    "numerical-integration",
    "cubic-splines",
    "root-finding",
    "constrained-optimization",
    "ode-solvers",
    "stiff-equations"
  ],
  "aliases": [
    "SciPy quad solve_ivp RK45 BDF",
    "brentq and SLSQP optimization",
    "stiff ODE integration"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Single-variable and multivariable calculus, basic differential equations and linear algebra"
  ],
  "related_entries": [
    "research-scientific-computing-arrays",
    "math-calculus-backprop",
    "math-stable-numerics",
    "or-linear-integer-routing"
  ],
  "technology_versions": {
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
      "title": "SciPy Integrate Reference",
      "url": "https://docs.scipy.org/doc/scipy/reference/integrate.html",
      "version": "SciPy 1.18.0 docs; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Adaptive quadrature via quad and initial-value ODE integration via solve_ivp (RK45, BDF)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "SciPy Optimize Reference",
      "url": "https://docs.scipy.org/doc/scipy/reference/optimize.html",
      "version": "SciPy 1.18.0 docs; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Bracketed root finding via brentq and constrained nonlinear minimization via minimize (SLSQP)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; SciPy 1.18.0"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python example verifies quad, CubicSpline, brentq, SLSQP constrained minimize and solve_ivp (RK45 vs BDF on a stiff 2D system) against exact analytical solutions.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Numerical quadrature, splines, optimization and ODE solvers

## Summary

Continuous scientific modeling relies on adaptive algorithms whose accuracy depends on smoothness, bracketing, constraints and stiffness. Use adaptive Gauss-Kronrod quadrature (`quad`) for low-dimensional integrals, cubic splines for smooth $C^2$ interpolation, bracketed root-finding (`brentq`) for guaranteed 1D convergence, gradient-aware solvers (`minimize`) for nonlinear constrained optimization, and implicit ODE methods (`BDF`/`Radau`) instead of explicit `RK45` whenever eigenvalues span widely separated timescales.

## Numerical quadrature (`scipy.integrate.quad`)

To approximate a 1D definite integral $I = \int_a^b f(x)\,dx$, `scipy.integrate.quad` wraps adaptive Gauss-Kronrod quadrature (QUADPACK), refining subintervals where local error estimates remain above tolerance:
$$
|I - \hat{I}| \le \max(\text{epsabs},\; \text{epsrel} \cdot |I|).
$$
It returns both the estimate $\hat{I}$ and an estimated absolute error bound `abserr`. Key practices:

- Specify known interior discontinuities or sharp kinks via `points=[...]` so the integrator splits intervals directly rather than wasting evaluations.
- Use `np.inf` for improper integrals; avoid truncating tails arbitrarily unless decay error is bounded explicitly.
- In $d > 3$ dimensions, nested tensor quadrature scales exponentially as $O(m^d)$—switch to quasi-Monte Carlo or Monte Carlo integration.

## Cubic spline interpolation

Given strictly increasing knots $x_0 < x_1 < \dots < x_n$ and values $y_i = f(x_i)$, a **cubic spline** $S(x)$ constructs piecewise cubic polynomials $S_i(x)$ on each interval $[x_i, x_{i+1}]$ satisfying:

- Interpolation: $S(x_i) = y_i$ for all $i$.
- Smoothness: $S, S', S''$ are continuous across interior knots ($C^2$).
- Boundary conditions: e.g., `not-a-knot` (default in `scipy.interpolate.CubicSpline`, enforcing $S'''$ continuity at $x_1, x_{n-1}$), `natural` ($S''(x_0)=S''(x_n)=0$), or `clamped` (prescribed endpoint slopes).

For smooth functions $f \in C^4[a,b]$ with max knot spacing $h$, cubic spline error scales as $O(h^4)$. Unlike high-degree global polynomials, splines avoid Runge's oscillation phenomenon on uniform grids; for noisy measurements, prefer smoothing splines (`UnivariateSpline`) rather than exact interpolation.

## Root finding (`scipy.optimize.brentq`)

When solving $g(x) = 0$ on a 1D interval $[a, b]$ where $g$ is continuous and $g(a)\cdot g(b) < 0$, **Brent's method** (`brentq`) combines inverse quadratic interpolation, secant steps and bisection fallbacks. It achieves superlinear convergence on smooth roots while guaranteeing the root never escapes the bracket.

Contrast with Newton-Raphson ($x_{k+1} = x_k - g(x_k)/g'(x_k)$): Newton converges quadratically near simple roots and generalizes to $\mathbb{R}^n$, but requires derivatives and can diverge far from a root or near flat slopes ($g'(x) \approx 0$). Always check bracket sign changes before calling `brentq`, and remember that even-multiplicity roots touching zero without crossing cannot be bracketed.

## Constrained and nonlinear optimization (`scipy.optimize.minimize`)

Consider the general nonlinear program:
$$
\min_{x \in \mathbb{R}^n} f(x) \quad \text{subject to} \quad g_i(x) \ge 0,\;\; h_j(x) = 0,\;\; l \le x \le u.
$$
At a regular local minimum $x^*$, Karush-Kuhn-Tucker (KKT) necessary conditions require primal feasibility, dual feasibility ($\mu_i \ge 0$), complementary slackness ($\mu_i g_i(x^*) = 0$) and stationarity:
$$
\nabla f(x^*) - \sum_i \mu_i \nabla g_i(x^*) - \sum_j \lambda_j \nabla h_j(x^*) = 0.
$$
In SciPy:

- **Unconstrained smooth:** `BFGS` or `L-BFGS-B` (with box bounds).
- **General nonlinear constraints:** `SLSQP` (Sequential Least Squares Programming) or `trust-constr` (interior-point/SQP with better handling of degenerate or large problems).
- Supply analytic gradients (`jac=...`) whenever practical; finite-difference gradients amplify rounding noise and cost $O(n)$ extra function evaluations per step.

Local solvers only guarantee **local** optima on non-convex problems—use multi-start initialization and verify feasibility residuals and KKT conditions after convergence.

## ODE solvers: explicit `RK45` vs stiff `BDF`

An initial-value problem (IVP) reads:
$$
\frac{dy}{dt} = f(t, y), \qquad y(t_0) = y_0.
$$
A system is **stiff** when the Jacobian $J = \partial f / \partial y$ has eigenvalues with negative real parts spanning many orders of magnitude (e.g., $\lambda_1 = -1$, $\lambda_2 = -1000$).

- **Explicit `RK45` (Dormand-Prince 5(4)):** Low cost per step and ideal for non-stiff smooth problems. However, its stability region is bounded—even after fast transients decay to zero, step size $h$ must remain $O(1/|\lambda_{\max}|)$ to avoid blow-up, causing massive function-evaluation counts (`nfev`).
- **Implicit `BDF` (Backward Differentiation Formula) or `Radau`:** A-stable/L-stable implicit methods solve nonlinear step equations using Newton iterations and the Jacobian (supplying analytic `jac` accelerates stiff solves sharply). Each step costs more linear algebra, yet step size scales with solution smoothness rather than the fastest eigenvalue, cutting total work by orders of magnitude on stiff chemistry, control, circuit or PDE-method-of-lines problems.

Note that **adaptive tolerances** (`rtol`, `atol`) control local truncation error per step, not necessarily global error over long time horizons; always halve tolerances and verify invariance of key observables.

## When to use and when not to use

Use `quad`, `CubicSpline`, `brentq` and `solve_ivp` when the governing equations are smooth, low-to-moderate dimensional and deterministic. Do not apply `RK45` to stiff systems (high `nfev` with tiny steps is the classic warning sign), do not use `CubicSpline` to extrapolate far outside $[x_0, x_n]$, and do not assume a single `minimize` call finds the global minimum of a multimodal objective.

## Common mistakes

- Passing noisy stochastic objectives into gradient-based `SLSQP` or `BFGS` relying on finite differences.
- Leaving `solve_ivp` at default `rtol=1e-3, atol=1e-6` when comparing against conservation laws or analytical solutions needing $10^{-8}$ accuracy.
- Ignoring `result.success` and `result.message` flags from `minimize` or `solve_ivp`.
- Using `brentq` on non-crossing roots or neglecting unit scaling when variables differ by $10^6\times$ in magnitude.

## Implementation

The following deterministic CPU script checks all five numerical primitives against known analytical answers: `quad` on $\int_0^\pi \sin(x)e^{-x/2}\,dx$, `CubicSpline` $L_\infty$ error on $\cos(x)$, `brentq` solving $\cos(x) - x = 0$, constrained `SLSQP` minimization on a quadratic with an active linear equality constraint, and `solve_ivp` comparing `RK45` vs `BDF` function evaluations (`nfev`) and error on a stiff 2D linear ODE ($\lambda = -1, -1000$).

```python
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize

# 1. Adaptive quadrature vs exact integral of exp(-x/2) * sin(x) on [0, pi]
f_int = lambda x: np.exp(-0.5 * x) * np.sin(x)
q_val, q_err = quad(f_int, 0.0, np.pi, epsabs=1e-12, epsrel=1e-12)
q_exact = 0.8 * (1.0 + np.exp(-0.5 * np.pi))
assert abs(q_val - q_exact) < 1e-11

# 2. Cubic spline interpolation error on smooth grid
xk = np.linspace(0.0, np.pi, 17)
cs = CubicSpline(xk, np.cos(xk))
xf = np.linspace(0.0, np.pi, 200)
spline_max_err = float(np.max(np.abs(cs(xf) - np.cos(xf))))

# 3. Bracketed root finding: cos(x) - x = 0 (Dottie number)
root = brentq(lambda x: np.cos(x) - x, 0.0, 1.0, xtol=1e-12)
root_res = abs(np.cos(root) - root)

# 4. Constrained optimization: min (x-2)^2 + (y-1)^2 s.t. x + y = 1
# Analytical KKT optimum: (x*, y*) = (1.0, 0.0), f* = 2.0
opt = minimize(
    lambda z: (z[0] - 2.0) ** 2 + (z[1] - 1.0) ** 2,
    x0=np.array([0.2, 0.8]),
    jac=lambda z: np.array([2.0 * (z[0] - 2.0), 2.0 * (z[1] - 1.0)]),
    method="SLSQP",
    constraints={"type": "eq", "fun": lambda z: z[0] + z[1] - 1.0},
    options={"ftol": 1e-12},
)
assert opt.success
opt_err = float(np.linalg.norm(opt.x - np.array([1.0, 0.0])))

# 5. Stiff 2D linear ODE: y' = A y, eigenvalues -1 and -1000
A = np.array([[-1.0, 0.0], [999.0, -1000.0]])
y0 = np.array([1.0, 0.0])
t_span = (0.0, 2.0)
t_eval = np.linspace(0.0, 2.0, 50)
exact = np.vstack(
    [np.exp(-t_eval), np.exp(-t_eval) - np.exp(-1000.0 * t_eval)]
)

sol_rk = solve_ivp(
    lambda _t, y: A @ y, t_span, y0, method="RK45", t_eval=t_eval, rtol=1e-7, atol=1e-9
)
sol_bdf = solve_ivp(
    lambda _t, y: A @ y,
    t_span,
    y0,
    method="BDF",
    jac=lambda _t, _y: A,
    t_eval=t_eval,
    rtol=1e-7,
    atol=1e-9,
)
err_rk = float(np.max(np.abs(sol_rk.y - exact)))
err_bdf = float(np.max(np.abs(sol_bdf.y - exact)))

print(
    f"quad_err={abs(q_val - q_exact):.2e} spline_err={spline_max_err:.2e} "
    f"root={root:.9f} root_res={root_res:.1e} opt_err={opt_err:.2e} "
    f"rk45_nfev={sol_rk.nfev} bdf_nfev={sol_bdf.nfev} "
    f"rk45_err={err_rk:.2e} bdf_err={err_bdf:.2e}"
)
```

## Evaluation and validation

Always validate numerical solvers with: (1) **method of manufactured solutions** or exact closed-form test cases; (2) **tolerance refinement** (tightening `rtol`/`atol` or grid spacing $h$ by $10\times$ and checking convergence order); (3) **conservation/invariant checks** (energy, probability mass, constraint residuals); and (4) **stiffness diagnostics** (comparing explicit vs implicit `nfev`).

## Computational considerations

Adaptive quadrature and `brentq` run in microseconds for smooth scalar functions. For stiff ODEs with large state dimension $n$, the dominant cost in `BDF` is factoring the $n \times n$ Jacobian; supply sparse Jacobian structure via `jac_sparsity` (graph coloring) when $A$ is sparse to drop complexity dramatically.

## References

- SciPy Developers, *SciPy Integrate Reference*: [https://docs.scipy.org/doc/scipy/reference/integrate.html](https://docs.scipy.org/doc/scipy/reference/integrate.html)
- SciPy Developers, *SciPy Optimize Reference*: [https://docs.scipy.org/doc/scipy/reference/optimize.html](https://docs.scipy.org/doc/scipy/reference/optimize.html)

## Related entries

- `research-scientific-computing-arrays`
- `math-calculus-backprop`
- `math-stable-numerics`
- `or-linear-integer-routing`
