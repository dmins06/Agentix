---
{
  "id": "research-scientific-computing-arrays",
  "title": "Scientific computing arrays, sparse matrices and conditioning",
  "domain": "research",
  "subdomain": "Scientific computing",
  "tags": [
    "numpy-broadcasting",
    "sparse-matrices",
    "linear-solvers",
    "matrix-conditioning",
    "numerical-error",
    "reproducible-notebooks"
  ],
  "aliases": [
    "SciPy sparse CSR CSC COO",
    "sparse linear solvers spsolve cg",
    "floating-point error analysis"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Linear algebra (eigenvalues, norms, SPD matrices) and Python array indexing"
  ],
  "related_entries": [
    "research-numerical-integration-odes",
    "math-factorization-conditioning",
    "math-stable-numerics",
    "research-methodology-reproducibility"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ],
    "scipy": [
      "1.18.0"
    ],
    "pandas": [
      "3.0.3"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "NumPy Documentation",
      "url": "https://numpy.org/doc/stable/",
      "version": "stable reference; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Broadcasting rules, dtype precision, contiguous memory layout and view-vs-copy semantics."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "SciPy Sparse Reference",
      "url": "https://docs.scipy.org/doc/scipy/reference/sparse.html",
      "version": "SciPy 1.18.0 docs; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "COO, CSR and CSC sparse matrix formats, sparse array APIs and direct/iterative linear solvers."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; SciPy 1.18.0; pandas 3.0.3"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python sparse 2D Laplacian solver, memory comparison, conditioning and float32-vs-float64 precision test executed deterministically on CPU. Jupyter notebook guidance is conceptual (Jupyter is not installed in this runtime).",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Scientific computing arrays, sparse matrices and conditioning

## Summary

Reliable scientific Python balances memory efficiency, vectorization speed and floating-point stability. Use explicit NumPy dtypes and stride-aware broadcasting for dense arrays, construct large structured operators in COO before converting to CSR/CSC for arithmetic and linear solves (`spsolve`, `cg`), bound solution error through matrix condition numbers, and enforce clean top-to-bottom execution for Pandas pipelines and interactive notebooks.

## NumPy broadcasting, dtypes and memory layout

NumPy stores dense arrays as typed contiguous buffers described by shape and **strides** (bytes stepped per axis increment). Two arrays are **broadcast-compatible** when, comparing dimensions right-to-left, each pair is equal or one equals $1$. Broadcasting is virtual (stride $0$ along stretched axes) and allocates no extra memory until materialized by an arithmetic operation.

Watch three common layout and precision details:

- **Dtype promotion and size:** `float64` (8 bytes, machine epsilon $\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$) provides ~15–17 decimal digits of precision; `float32` (4 bytes, $\epsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$) provides ~6–7 digits and halves bandwidth/memory at the cost of earlier rounding failure in ill-conditioned sums or linear systems.
- **Row-major (C) vs column-major (F) order:** Iterating or reducing along the contiguous inner axis maximizes CPU cache hits. Basic slices return zero-copy **views**; fancy/boolean indexing returns **copies**.
- **Implicit broadcast traps:** Adding shape `(n,)` to `(n, 1)` silently creates an `(n, n)` matrix (e.g., $n=50{,}000 \implies 20\text{ GB}$ of `float64`), crashing jobs with OOM errors. Assert shapes explicitly before outer operations.

## SciPy sparse formats: COO, CSR and CSC

When a matrix $A \in \mathbb{R}^{n \times n}$ has $\operatorname{nnz} \ll n^2$ nonzeros, sparse formats store only nonzero entries plus indices ($O(\operatorname{nnz} + n)$ bytes vs $O(n^2)$ dense). Note that SciPy is transitioning toward `scipy.sparse` array objects (`coo_array`, `csr_array`, `csc_array`) where `*` denotes elementwise multiplication and `@` denotes matrix multiplication.

| Format | Stored arrays | Fast operations | Slow / avoid |
| --- | --- | --- | --- |
| **COO** (Coordinate) | `row`, `col`, `data` | Incremental construction, duplicate summing upon conversion | Row/column slicing, repeated MatVec |
| **CSR** (Compressed Sparse Row) | `indptr` ($n+1$), `indices`, `data` | Matrix-vector products (`A @ x`), row slicing, iterative solvers | Incremental single-entry insertion, column slicing |
| **CSC** (Compressed Sparse Column) | `indptr` ($n+1$), `indices`, `data` | Column slicing, direct LU factorization (`spsolve` converts to CSC) | Incremental insertion, row slicing |

Standard workflow: assemble finite-element, graph-Laplacian or constraint triplets in COO, then call `.tocsr()` for iterative solves/matvecs or `.tocsc()` for direct solves.

## Direct and iterative sparse linear solvers

For sparse linear systems $A x = b$:

- **Direct solver (`scipy.sparse.linalg.spsolve`):** Uses sparse LU factorization (SuperLU). Exact up to rounding error ($\sim \kappa(A)\epsilon_{\text{mach}}$), insensitive to eigenvalue clustering, and ideal for small-to-medium 1D/2D problems or multiple right-hand sides (with `splu` factorization reuse). Fill-in causes memory and time to grow rapidly for large 3D meshes.
- **Iterative solver (`scipy.sparse.linalg.cg`):** Conjugate Gradient solves **symmetric positive definite (SPD)** systems using only matrix-vector products `A @ v`. Memory is $O(\operatorname{nnz} + n)$. Its error after $k$ iterations satisfies:
$$
\frac{\|x_k - x^*\|_A}{\|x_0 - x^*\|_A} \le 2\left(\frac{\sqrt{\kappa_2(A)} - 1}{\sqrt{\kappa_2(A)} + 1}\right)^k,
$$
where $\|v\|_A = \sqrt{v^\top A v}$ and $\kappa_2(A) = \lambda_{\max}(A) / \lambda_{\min}(A)$. Without preconditioning, large $\kappa_2(A)$ slows convergence; use incomplete LU/Cholesky, Jacobi diagonal scaling or algebraic multigrid preconditioners (`M` argument) for large ill-conditioned systems. For non-symmetric matrices, switch to `gmres` or `bicgstab`.

## Matrix conditioning and numerical error analysis

Floating-point error separates into **rounding/cancellation error** (algorithmic) and **problem sensitivity** (conditioning). Let $\hat{x}$ solve $(A + \Delta A)\hat{x} = b + \Delta b$ with $A x = b$. The relative forward error is bounded by:
$$
\frac{\|\hat{x} - x\|}{\|x\|} \le \kappa(A)\left(\frac{\|\Delta A\|}{\|A\|} + \frac{\|\Delta b\|}{\|b\|}\right) \quad \text{(to first order)},
$$
where $\kappa(A) = \|A\| \|A^{-1}\|$. In double precision, a system with $\kappa(A) \approx 10^{10}$ loses roughly 10 digits of accuracy, leaving only ~6 reliable digits even with a backward-stable solver. Notice also that **small residual** $\|A\hat{x} - b\| / \|b\|$ guarantees a small *backward* error, not necessarily a small *forward* error when $\kappa(A)$ is huge.

Avoid forming normal equations $A^\top A$ explicitly in least squares because $\kappa_2(A^\top A) = \kappa_2(A)^2$; use QR or SVD factorizations instead.

## Pandas and Jupyter reproducibility notes

Conceptual workflow hygiene (note: Jupyter is not installed in the verification runtime):

- **Pandas reproducibility:** Specify explicit `dtype` maps on load, avoid chained assignment (always use `.loc`/`.assign`), sort index/keys before deterministic reductions or merges, and record `pandas` version because copy-on-write semantics changed across major releases (Pandas 3.x enables Copy-on-Write by default).
- **Notebook reproducibility:** Hidden mutable cell state and out-of-order execution are leading causes of irreproducible research scripts. Treat notebooks as presentation/exploration layers: extract core logic into importable Python modules tested with unit tests, run "Restart Kernel and Run All" before archiving, and clear large inline binary outputs or store versioned figures separately from git diffs.

## When to use and when not to use

Use dense NumPy/BLAS when density exceeds roughly 5–10% or $n$ is small enough that dense cache locality beats sparse index indirection. Use sparse formats and `cg`/`spsolve` when matrices are large and structured (graphs, PDE discretizations, recommender/text matrices). Never compute `inv(A)` just to multiply `inv(A) @ b`—solving $Ax = b$ directly is both faster and more accurate.

## Common mistakes

- Accidentally broadcasting `(n,)` with `(n, 1)` into an unintended dense `(n, n)` tensor.
- Inserting nonzeros one-by-one into CSR/CSC matrices inside a Python loop (quadratic reallocation cost instead of COO assembly).
- Using `cg` on indefinite or non-symmetric matrices where convergence guarantees fail.
- Checking `float32` vs `float64` equality with `==` instead of `np.allclose` with dtype-appropriate tolerances.
- Trusting a tiny residual $\|b - A\hat{x}\|$ as proof of accuracy without estimating $\kappa(A)$.

## Implementation

The following deterministic CPU script assembles a 2D 5-point finite-difference Poisson/Laplacian matrix ($n = 40 \times 40 = 1600$) in COO, converts to CSR/CSC, verifies sparse vs dense memory savings, solves with both `spsolve` and Jacobi-preconditioned `cg`, and demonstrates floating-point cancellation loss comparing `float32` vs `float64` on a near-equal subtraction test and conditioned linear system.

```python
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, spsolve


def poisson_2d_coo(grid: int) -> sparse.coo_array:
    n = grid * grid
    idx = np.arange(n).reshape(grid, grid)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.full(n, 4.0)]
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        r0 = slice(max(0, -dr), grid - max(0, dr))
        c0 = slice(max(0, -dc), grid - max(0, dc))
        r1 = slice(max(0, dr), grid - max(0, -dr))
        c1 = slice(max(0, dc), grid - max(0, -dc))
        rows.append(idx[r0, c0].ravel())
        cols.append(idx[r1, c1].ravel())
        vals.append(np.full((grid - abs(dr)) * (grid - abs(dc)), -1.0))
    return sparse.coo_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )


grid = 40
A_coo = poisson_2d_coo(grid)
A_csr = A_coo.tocsr()
A_csc = A_coo.tocsc()
n = A_csr.shape[0]

dense_bytes = n * n * np.dtype(np.float64).itemsize
csr_bytes = A_csr.data.nbytes + A_csr.indices.nbytes + A_csr.indptr.nbytes
compression = dense_bytes / csr_bytes

rng = np.random.default_rng(2026)
x_true = rng.standard_normal(n)
b = A_csr @ x_true

x_direct = spsolve(A_csc, b)
iters = {"count": 0}


def count_iter(_xk):
    iters["count"] += 1


M = LinearOperator(A_csr.shape, matvec=lambda v: v / A_csr.diagonal())
x_cg, info = cg(A_csr, b, rtol=1e-10, atol=0.0, M=M, callback=count_iter)
assert info == 0

err_direct = float(np.linalg.norm(x_direct - x_true) / np.linalg.norm(x_true))
err_cg = float(np.linalg.norm(x_cg - x_true) / np.linalg.norm(x_true))

# Conditioning and dtype precision demonstration: (a + b) - a
a32, b32 = np.float32(1e8), np.float32(1.0)
a64, b64 = np.float64(1e8), np.float64(1.0)
loss_32 = float(abs(((a32 + b32) - a32) - 1.0))
loss_64 = float(abs(((a64 + b64) - a64) - 1.0))

# Small Hilbert matrix conditioning check
H8 = 1.0 / (np.arange(1, 9)[:, None] + np.arange(1, 9)[None, :] - 1.0)
cond_h8 = float(np.linalg.cond(H8))

print(
    f"n={n} nnz={A_csr.nnz} mem_ratio={compression:.1f}x "
    f"direct_err={err_direct:.2e} cg_err={err_cg:.2e} cg_iters={iters['count']} "
    f"f32_cancel={loss_32:.2f} f64_cancel={loss_64:.1e} cond_H8={cond_h8:.2e}"
)
```

## Evaluation and validation

Validate sparse assembly by checking matrix symmetry (`(A - A.T).nnz == 0` when expected), exact row sums or manufactured solutions $b = A x_{\text{true}}$, and relative residual $\|Ax - b\| / \|b\|$. Compare solver outputs against known ground truth at multiple grid refinements and test boundary sensitivity with both `float32` and `float64` when precision-critical quantities are computed.

## Computational considerations

For a 2D $m \times m$ grid ($n = m^2$), CSR storage is $O(n)$ while dense storage is $O(n^2)$. Sparse matrix-vector products are memory-bandwidth bound; keeping `indices` sorted (`A.sort_indices()`) and reusing buffers minimizes latency. Preconditioned CG typically converges in $O(m) = O(\sqrt{n})$ iterations on 2D Poisson problems without a preconditioner, and faster with algebraic multigrid or incomplete factorizations.

## References

- NumPy Developers, *NumPy Documentation*: [https://numpy.org/doc/stable/](https://numpy.org/doc/stable/)
- SciPy Developers, *SciPy Sparse Reference*: [https://docs.scipy.org/doc/scipy/reference/sparse.html](https://docs.scipy.org/doc/scipy/reference/sparse.html)

## Related entries

- `research-numerical-integration-odes`
- `math-factorization-conditioning`
- `math-stable-numerics`
- `research-methodology-reproducibility`
