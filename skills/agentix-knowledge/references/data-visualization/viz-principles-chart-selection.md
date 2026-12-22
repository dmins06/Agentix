---
{
  "id": "viz-principles-chart-selection",
  "title": "Data visualization principles, chart selection and integrity",
  "domain": "data-visualization",
  "subdomain": "Visual encoding and design",
  "tags": [
    "data-visualization",
    "chart-selection",
    "perceptual-encoding",
    "colorblind-safe",
    "visual-integrity",
    "simpsons-paradox"
  ],
  "aliases": [
    "perceptual encoding hierarchy",
    "misleading chart pitfalls",
    "Okabe-Ito accessible palettes"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "Descriptive statistics (mean, median, quartiles, correlation) and basic data types"
  ],
  "related_entries": [
    "viz-python-matplotlib-dashboards",
    "stats-descriptive",
    "research-statistical-evaluation",
    "causal-inference-methods"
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
      "title": "NIST/SEMATECH Engineering Statistics Handbook",
      "url": "https://www.itl.nist.gov/div898/handbook/",
      "version": "web handbook; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Exploratory graphical techniques for distributions, outliers, relationships and honest statistical reporting."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Matplotlib Quick Start",
      "url": "https://matplotlib.org/stable/users/explain/quick_start.html",
      "version": "Matplotlib 3.11.1 docs; accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Figure composition, perceptually uniform colormaps and labeled visual encodings."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPython 3.13.15; CPU; float64 unless specified",
    "NumPy 2.5.1; Matplotlib 3.11.1 (Agg backend)"
  ],
  "verification_notes": "Source URLs verified HTTP 200 on 2026-12-22. Python script verifies Simpson's paradox sign reversal, truncated-axis area distortion, WCAG relative luminance contrast, and perceptual monotonicity of viridis vs jet colormaps without writing image files.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Data visualization principles, chart selection and integrity

## Summary

Effective data visualization maps quantitative and categorical structure onto visual channels aligned with human perception—prioritizing position along a common scale over length, angle, area and color—while matching chart grammar to the analytical question. Prevent distortion by avoiding truncated bar axes, arbitrary dual axes, non-uniform rainbow colormaps and unstratified aggregates vulnerable to Simpson's paradox, and design for accessibility with colorblind-safe palettes and direct labels.

## Perceptual encoding hierarchy

Human perception extracts numeric values with sharply different accuracy depending on the visual channel (ordered roughly from most to least accurate for quantitative decoding, following Cleveland–McGill perceptual rankings):

1. **Position along a common aligned scale:** Scatter plots, dot plots, aligned bar/line charts.
2. **Position on non-aligned scales:** Small multiples with separate baselines (easier when axes share limits).
3. **Length:** Stacked bar segments beyond the baseline.
4. **Direction / slope and angle:** Line slopes, pie/donut slices (humans struggle to compare subtle angle differences accurately).
5. **Area:** Bubble sizes, treemaps (scale **area** linearly with data value, not radius: $r \propto \sqrt{v}$, otherwise visual distortion grows quadratically).
6. **Color luminance / saturation:** Sequential heatmaps and choropleths (good for patterns, weak for exact reading).
7. **Color hue:** Reserved primarily for **categorical** grouping rather than ordered magnitudes.

Always assign the primary quantitative variable to the highest-ranked available channel (position), leaving shape, hue or facets for secondary attributes.

## Chart selection matrix

Choose the chart by the analytical task rather than novelty:

| Analytical question | Primary recommended charts | Avoid / caveat |
| --- | --- | --- |
| **Distribution** | Histogram, KDE (with raw rug), ECDF, box/violin/strip plot | Bar chart of means alone (hides skew, bimodality, outliers) |
| **Comparison (categories)** | Horizontal bar chart (sorted), Cleveland dot plot, grouped/faceted bars | 3D bars, pie charts with $> 4$ slices |
| **Trend (over time)** | Line chart, area chart (anchored at 0 for totals), step plot | Connecting unordered categories with lines |
| **Relationship (2+ vars)** | Scatter plot (alpha/hexbin when dense), bubble chart (area-scaled), pair grid | Overplotted opaque points masking density |
| **Composition (part-to-whole)** | Stacked bar (count or 100%), slope chart, treemap (hierarchical) | Pie charts for small cross-group comparisons |
| **Uncertainty** | Error bars (explicitly labeled SD/SE/CI), shaded CI bands, interval/forest plots | Ambiguous whiskers without stating estimator or sample size $n$ |

## Misleading-chart pitfalls

- **Truncated bar axes:** Bar charts encode magnitude through **length from zero**. Starting the y-axis at $y_0 > 0$ magnifies visual ratios by $\frac{y_{\max} - y_0}{y_{\min} - y_0}$ relative to true ratio $y_{\max} / y_{\min}$. (Line charts and dot plots *may* zoom axes when absolute baseline is irrelevant, provided axis limits are prominent and explicitly noted.)
- **Arbitrary dual y-axes:** Plotting two unrelated scales on one panel lets an author fabricate visual crossings or correlations simply by rescaling one axis. Prefer vertically stacked aligned panels (small multiples) sharing the same x-axis, or index both series to a common base ($100$ at $t_0$).
- **Rainbow (`jet`) colormaps:** Hue changes non-uniformly and luminance rises and falls sharply in the middle (yellow/cyan bands), creating **false perceptual edges** where data changes smoothly and becoming unreadable in grayscale or color-vision deficiency. Use perceptually uniform sequential maps (`viridis`, `cividis`, `magma`) or diverging maps (`coolwarm`, `RdBu_r`) centered at a meaningful zero/neutral value.
- **Simpson's paradox:** An aggregate chart can show a trend that **reverses** within every subgroup because of a confounding covariate or unequal subgroup weights. Always check key stratification variables (cohort, region, severity) before drawing causal or policy conclusions from pooled summaries.
- **Aspect-ratio distortion:** Extreme stretching exaggerates or flattens slopes; aim for balanced aspect ratios where typical rate-of-change segments are informative.

## Colorblind-safe palettes and accessibility

Roughly 8% of males and 0.5% of females exhibit red–green color-vision deficiency (deuteranopia/protanopia). Practical accessibility standards:

- Use validated qualitative palettes such as **Okabe–Ito** (`#E69F00`, `#56B4E9`, `#009E73`, `#F0E442`, `#0072B2`, `#D55E00`, `#CC79A7`, `#000000`) rather than raw red/green pairs.
- Encode categories **redundantly** using marker shapes, line dashes, hatching or **direct text labels** alongside color so charts remain legible in grayscale printing.
- Maintain sufficient text/background luminance contrast (WCAG 2.x guideline: $\ge 4.5{:}1$ for normal body text, $\ge 3{:}1$ for large text/graphical marks). Let $R, G, B \in [0, 1]$ be linearized sRGB channels; relative luminance is:
$$
L = 0.2126 R + 0.7152 G + 0.0722 B, \qquad \text{CR} = \frac{L_{\text{lighter}} + 0.05}{L_{\text{darker}} + 0.05}.
$$
- Provide concise descriptive alt-text summarizing the main pattern, axis units and key anomaly rather than repeating the title.

## Visual storytelling and hierarchy

Structure analytical figures around a clear takeaway:

1. **Action title and subtitle:** State the *finding* (title) and the *metric, population, unit and time window* (subtitle).
2. **Data-ink discipline:** Remove redundant borders (top/right spines), heavy gridlines, decorative 3D effects and unnecessary legends (direct end-of-line labeling reduces eye travel).
3. **Focal contrast:** Highlight the series of interest in a strong hue while muting context baselines in light neutral gray.
4. **Honest annotation:** Call out sample size $n$, aggregation method, uncertainty definition, exclusions and data source directly in the caption or footer.

## When to use and when not to use

Apply these design rules to every analytical report, paper figure, dashboard and monitoring chart. When exact individual lookups matter more than visual pattern recognition (e.g., financial ledgers, regulatory thresholds), pair or replace graphics with a cleanly aligned table.

## Common mistakes

- Encoding continuous ordered quantities with categorical rainbow hues.
- Putting a pie chart next to a second pie chart to compare subgroup shifts over time (use grouped bars or a slope chart).
- Plotting mean $\pm$ error bars without labeling whether whiskers show SD, SE or 95% CI, and omitting $n$.
- Relying on color alone to distinguish critical alerts or overlapping time series.
- Presenting pooled totals without checking subgroup disaggregations for Simpson's paradox.

## Implementation

The following deterministic CPU script audits three quantitative visualization integrity properties: (1) Simpson's paradox sign reversal between overall pooled success rate and stratified subgroup rates; (2) visual distortion factor from truncating a bar-chart baseline; and (3) WCAG relative-luminance contrast checks on Okabe–Ito ink colors plus perceptual luminance monotonicity of `viridis` versus `jet` from `matplotlib.colormaps`.

```python
import matplotlib as mpl
import numpy as np


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def relative_luminance(rgb: tuple[float, float, float]) -> float:
    lin = srgb_to_linear(np.asarray(rgb, dtype=float))
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(rgb1: tuple[float, float, float], rgb2: tuple[float, float, float]) -> float:
    l1, l2 = relative_luminance(rgb1), relative_luminance(rgb2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


# 1. Simpson's paradox: Treatment A beats B in BOTH easy and hard cases, yet loses overall
# Format: (successes, total)
easy_A, easy_B = (81, 87), (234, 270)
hard_A, hard_B = (192, 263), (55, 80)

rate_easy_A, rate_easy_B = easy_A[0] / easy_A[1], easy_B[0] / easy_B[1]
rate_hard_A, rate_hard_B = hard_A[0] / hard_A[1], hard_B[0] / hard_B[1]
rate_all_A = (easy_A[0] + hard_A[0]) / (easy_A[1] + hard_A[1])
rate_all_B = (easy_B[0] + hard_B[0]) / (easy_B[1] + hard_B[1])

assert rate_easy_A > rate_easy_B and rate_hard_A > rate_hard_B
assert rate_all_A < rate_all_B

# 2. Truncated bar-chart distortion factor (true: 98 vs 95; baseline truncated to 94)
y_hi, y_lo, y_base = 98.0, 95.0, 94.0
true_ratio = y_hi / y_lo
trunc_ratio = (y_hi - y_base) / (y_lo - y_base)
distortion_factor = trunc_ratio / true_ratio

# 3. Colormap luminance monotonicity: viridis vs jet (rainbow)
t = np.linspace(0.0, 1.0, 256)
lum_viridis = np.array([relative_luminance(c[:3]) for c in mpl.colormaps["viridis"](t)])
lum_jet = np.array([relative_luminance(c[:3]) for c in mpl.colormaps["jet"](t)])

viridis_reversals = int(np.sum(np.diff(lum_viridis) < 0))
jet_reversals = int(np.sum(np.diff(lum_jet) < 0))

# 4. WCAG contrast against white (#FFFFFF) for dark Okabe-Ito Blue (#0072B2) vs Yellow (#F0E442)
white = (1.0, 1.0, 1.0)
okabe_blue = (0.0, 0x72 / 255.0, 0xB2 / 255.0)
okabe_yellow = (0xF0 / 255.0, 0xE4 / 255.0, 0x42 / 255.0)
cr_blue = contrast_ratio(okabe_blue, white)
cr_yellow = contrast_ratio(okabe_yellow, white)

print(
    f"simpson_reversal=True A_all={rate_all_A:.3f} B_all={rate_all_B:.3f} "
    f"trunc_ratio={trunc_ratio:.2f}x true_ratio={true_ratio:.2f}x "
    f"distort={distortion_factor:.2f}x viridis_rev={viridis_reversals} "
    f"jet_rev={jet_reversals} cr_blue={cr_blue:.2f} cr_yellow={cr_yellow:.2f}"
)
```

## Evaluation and validation

Before publishing a chart, perform a five-point visual audit: (1) inspect in simulated grayscale to confirm redundant encodings remain distinguishable; (2) check that bar baselines start at zero and area glyphs scale with $\sqrt{v}$; (3) verify every uncertainty bar defines its estimator and $n$; (4) confirm no dual-axis visual coincidence is implied; and (5) stratify key summaries to rule out Simpson's paradox.

## Computational considerations

Overplotting large scatter datasets ($> 10^5$ points) stalls rendering and obscures density; aggregate first into 2D histograms (`hexbin`/`hist2d`), datashading bins or stratified quantiles before passing coordinates to plotting libraries.

## References

- NIST/SEMATECH, *Engineering Statistics Handbook*: [https://www.itl.nist.gov/div898/handbook/](https://www.itl.nist.gov/div898/handbook/)
- Matplotlib Developers, *Matplotlib Quick Start*: [https://matplotlib.org/stable/users/explain/quick_start.html](https://matplotlib.org/stable/users/explain/quick_start.html)

## Related entries

- `viz-python-matplotlib-dashboards`
- `stats-descriptive`
- `research-statistical-evaluation`
- `causal-inference-methods`
