---
{
  "id": "viz-python-matplotlib-dashboards",
  "title": "Matplotlib OO API, small multiples and dashboard trade-offs",
  "domain": "data-visualization",
  "subdomain": "Python plotting and dashboards",
  "tags": [
    "matplotlib",
    "object-oriented-api",
    "small-multiples",
    "confidence-bands",
    "headless-rendering",
    "dashboards"
  ],
  "aliases": [
    "Matplotlib fig ax Agg backend",
    "Seaborn Plotly BI trade-offs",
    "time-series and geospatial plots"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "Basic NumPy arrays, Python plotting concepts and descriptive uncertainty intervals"
  ],
  "related_entries": [
    "viz-principles-chart-selection",
    "research-statistical-evaluation",
    "stats-descriptive",
    "ts-temporal-validation"
  ],
  "technology_versions": {
    "numpy": [
      "2.5.1"
    ],
    "matplotlib": [
      "3.11.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Matplotlib Quick Start",
      "url": "https://matplotlib.org/stable/users/explain/quick_start.html",
      "version": "Matplotlib 3.11.1 docs; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Object-oriented Figure and Axes API, Artist hierarchy, subplots and headless rendering."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Seaborn Documentation",
      "url": "https://seaborn.pydata.org/",
      "version": "web documentation; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Statistical plotting abstractions built on Matplotlib (conceptual comparison; not installed in runtime)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Plotly Python Documentation",
      "url": "https://plotly.com/python/",
      "version": "web documentation; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Interactive web-based charting and hover/zoom capabilities (conceptual comparison; not installed in runtime)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; Matplotlib 3.11.1 (Agg backend)"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python OO-API small-multiples figure renders in memory to io.BytesIO() under Agg backend and verifies PNG magic bytes and nonzero byte size. Seaborn, Plotly and BI dashboard tools are conceptual only (not installed in this runtime).",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Matplotlib OO API, small multiples and dashboard trade-offs

## Summary

For reproducible, publication-grade Python figures and automated pipelines, build charts with Matplotlib's explicit object-oriented API (`fig, ax`) and the headless `Agg` backend rather than implicit `pyplot` global state. Present uncertainty clearly with shaded confidence bands, compare groups without clutter via aligned small multiples, and select between Matplotlib, Seaborn, Plotly and BI tools based on interactivity, governance and statistical customization needs.

## Matplotlib object-oriented API and headless `Agg`

Matplotlib distinguishes two interfaces: the stateful MATLAB-like `pyplot` API (implicit current figure/axes) and the explicit **object-oriented (OO) API** (`fig, ax = plt.subplots(...)`). Always prefer the OO API in libraries, pipelines and multi-panel scripts because:

- Every artist (`Line2D`, `PolyCollection`, `Text`, `Axis`) attaches explicitly to a named `Axes` instance, eliminating accidental cross-panel overwrites.
- Functions can accept `ax: matplotlib.axes.Axes` and return it, making visual components composable and unit-testable.
- Calling `plt.close(fig)` after export prevents unbounded memory growth inside batch reporting loops.

In headless CI servers, containers or background workers without X11/Wayland displays, select the raster `Agg` backend **before** importing `pyplot`:

```text
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```

Use `layout="constrained"` (replacing legacy `tight_layout`) to avoid clipped labels, titles and colorbars across multi-panel layouts. Export vector formats (`SVG`/`PDF`) for print publications and resolution-specified PNG (`dpi=150`–`300`) or in-memory `io.BytesIO` buffers for web/automated artifacts.

## Error bands and confidence intervals

When plotting repeated trajectories or estimated curves $y(t)$ with point estimates $\hat{\mu}(t)$ and uncertainty bounds $[\hat{L}(t), \hat{U}(t)]$:

- Compute exact intervals upstream (e.g., bootstrap percentile bands, $t$-intervals $\hat{\mu}(t) \pm t_{1-\alpha/2, n-1} \cdot s(t)/\sqrt{n}$, or quantile bands $[q_{0.1}, q_{0.9}]$).
- Draw the central curve on top (`zorder=3`) and the translucent uncertainty ribbon underneath using `ax.fill_between(t, L, U, alpha=0.2, linewidth=0)`.
- Always state inside the legend or subtitle **what** the band represents (e.g., "95% CI, $n=24$ runs" vs "10th–90th percentile")—never leave an unlabeled shaded region.
- Note that overlapping pointwise 95% intervals do **not** precisely test pointwise significance, and **pointwise** bands underestimate simultaneous band width across an entire curve.

## Small multiples for clean comparisons

When more than 3–4 series overlap on one plot ("spaghetti chart"), split them into **small multiples** (`fig, axs = plt.subplots(nrows, ncols, sharex=True, sharey=True)`):

- Shared `sharex`/`sharey` limits preserve direct visual comparison without misleading rescaling.
- Optionally plot all other series muted in light gray behind each panel's highlighted series so viewers judge local curves against the global envelope.
- Label inner panels minimally (suppress repeated tick labels) and place one shared axis title using `fig.supxlabel` / `fig.supylabel`.

## Tool selection trade-offs: Matplotlib vs Seaborn vs Plotly vs BI

Note: Seaborn, Plotly and commercial BI platforms are **not installed** in the verification runtime; the matrix below summarizes conceptual engineering trade-offs.

| Tool category | Best fit | Strengths | Trade-offs / limitations |
| --- | --- | --- | --- |
| **Matplotlib** (`3.11.1`, installed) | Papers, automated batch PDFs/PNGs, custom scientific plots | Total artist control, deterministic headless rendering, minimal dependencies | Verbose boilerplate for complex statistical/interactive views |
| **Seaborn** (conceptual) | Fast exploratory statistical graphics in notebooks | High-level grammar for grouped distributions, facets and regression bands on DataFrames | Still wraps Matplotlib (static unless extended); defaults require auditing for publication |
| **Plotly** (conceptual) | Interactive web apps, hover inspection, zoom/pan sharing | Browser-native HTML/JSON output, rich tooltips, linked subplots | Larger payload size, heavier runtime, static print styling less fine-grained |
| **BI tools** (Power BI, Tableau, Looker, Metabase — conceptual) | Executive KPI monitoring, governed self-service slicing | Role-based access, scheduled refreshes, SQL semantic layers, stakeholder adoption | Weak statistical modeling, limited custom geometry, vendor lock-in and git-diff opacity |

Rule of thumb: use **Matplotlib** for reproducible static artifacts and custom scientific figures, **Seaborn** for rapid statistical EDA, **Plotly** for interactive engineering diagnostics, and **BI platforms** for governed operational KPIs consumed by non-technical teams.

## Time-series and geospatial visualization principles

### Time-series plots

- Display chronological time left-to-right with regular spacing; indicate **missing intervals explicitly** as line breaks (`NaN`) rather than interpolating silently across outages.
- Separate trend, seasonality and residual components visually when monitoring periodic workloads, and annotate known regime changes (deployments, holidays, schema migrations) with subtle vertical lines.
- Use rolling windows matched to the dominant cycle (e.g., 7-day rolling mean on daily traffic) to reveal signal without erasing short-duration anomalies; plot raw observations lightly beneath the smoothed line.

### Geospatial visualization

- **Map projection choice:** Avoid Mercator for world area comparisons because high-latitude regions appear drastically inflated; prefer equal-area projections (e.g., Equal Earth, Albers) for choropleths and density maps.
- **Normalize counts by area or population:** Raw case/event counts in choropleths largely recreate a population density map. Plot rates (per 100k residents or per $\text{km}^2$) using perceptually uniform sequential or diverging palettes.
- **Zero-overplot discipline:** For dense coordinates, aggregate into hexagonal bins or H3 cells instead of plotting opaque dots.

## When to use and when not to use

Use Matplotlib OO API with `Agg` for CI pipelines, automated experiment reports, PDF/SVG paper graphics and tight memory-bounded server rendering. Choose interactive web tools or BI dashboards when stakeholders must filter slices dynamically, drill into individual records or inspect live streaming telemetry.

## Common mistakes

- Mixing `plt.gca()`/`plt.plot()` calls with explicit `ax` objects inside multi-panel scripts.
- Leaving figures open inside loops (`plt.close(fig)` omitted), leaking hundreds of MB of RAM.
- Forgetting `matplotlib.use("Agg")` before importing `pyplot` on headless Linux machines, causing backend initialization crashes.
- Creating unshared y-axes inside small multiples without loudly highlighting the differing scales.
- Saving raw counts into geographic choropleths instead of population-normalized rates.

## Implementation

The following deterministic CPU script configures the headless `Agg` backend, builds a 1×3 small-multiples figure with shared axes using Matplotlib's OO API, plots mean trajectories with 95% confidence bands and muted global context curves in the Okabe–Ito palette, renders the PNG strictly in memory via `io.BytesIO()`, verifies the 8-byte PNG signature and nonzero size, and closes the figure cleanly.

```python
import io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

rng = np.random.default_rng(20261222)
t = np.linspace(0.0, 20.0, 41)
n_runs = 24
specs = [
    ("Control", 0.0, 0.06, "#56B4E9"),
    ("Schedule A", 0.045, 0.09, "#0072B2"),
    ("Schedule B", 0.075, 0.14, "#D55E00"),
]

series = {}
for name, rate, noise, _color in specs:
    base = 1.0 - np.exp(-rate * t)
    runs = base[None, :] + rng.normal(0.0, noise, size=(n_runs, len(t)))
    mean = runs.mean(axis=0)
    se = runs.std(axis=0, ddof=1) / np.sqrt(n_runs)
    ci_half = 1.96 * se
    series[name] = (mean, mean - ci_half, mean + ci_half)

fig, axs = plt.subplots(
    1, 3, figsize=(9.6, 3.2), sharex=True, sharey=True, layout="constrained"
)

for ax, (name, _rate, _noise, color) in zip(axs, specs):
    # Muted context curves from other groups
    for other_name, (o_mean, _o_lo, _o_hi) in series.items():
        if other_name != name:
            ax.plot(t, o_mean, color="#CCCCCC", linewidth=1.0, zorder=1)
    mean, lo, hi = series[name]
    ax.fill_between(
        t, lo, hi, color=color, alpha=0.22, linewidth=0.0, label="95% CI", zorder=2
    )
    ax.plot(t, mean, color=color, linewidth=2.0, label="Mean", zorder=3)
    ax.set_title(name, fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#EAEAEA", linewidth=0.7, zorder=0)

axs[0].set_ylabel("Normalized score")
fig.supxlabel("Epoch / time step")
fig.suptitle(
    f"Small-multiples comparison with pointwise 95% CI bands (n={n_runs} runs)",
    fontsize=11,
)

buf = io.BytesIO()
fig.savefig(buf, format="png", dpi=120)
plt.close(fig)

png_bytes = buf.getvalue()
assert png_bytes[:8] == PNG_MAGIC
assert len(png_bytes) > 1024

print(
    f"backend={matplotlib.get_backend()} panels={len(axs)} "
    f"png_magic_ok=True bytes={len(png_bytes)}"
)
```

## Evaluation and validation

Verify automated visualization pipelines with headless smoke checks: assert PNG/SVG magic bytes and non-trivial file size in memory, verify `plt.get_fignums() == []` after rendering loops (zero leaked figures), and perform periodic human visual inspection of sample outputs to catch clipped text, overlapping direct labels or misleading shared bounds.

## Computational considerations

In `Agg` raster rendering, cost scales with pixel count (`figsize * dpi**2`) and artist count (many individual `Line2D`/`Patch` objects). Use `LineCollection`/`PolyCollection` or rasterize dense inner scatter layers (`ax.scatter(..., rasterized=True)`) when exporting vector PDFs containing tens of thousands of points.

## References

- Matplotlib Developers, *Matplotlib Quick Start*: [https://matplotlib.org/stable/users/explain/quick_start.html](https://matplotlib.org/stable/users/explain/quick_start.html)
- Seaborn Developers, *Seaborn Documentation*: [https://seaborn.pydata.org/](https://seaborn.pydata.org/)
- Plotly, *Plotly Python Documentation*: [https://plotly.com/python/](https://plotly.com/python/)

## Related entries

- `viz-principles-chart-selection`
- `research-statistical-evaluation`
- `stats-descriptive`
- `ts-temporal-validation`
