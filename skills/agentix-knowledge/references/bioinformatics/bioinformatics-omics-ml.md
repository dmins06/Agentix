---
{
  "id": "bioinformatics-omics-ml",
  "title": "Bioinformatics and omics ML: sequences, k-mers, batch effects, and FDR control",
  "domain": "bioinformatics",
  "subdomain": "Sequence analysis and high-dimensional omics",
  "tags": [
    "bioinformatics",
    "genomics",
    "k-mer",
    "batch-effects",
    "fdr",
    "benjamini-hochberg"
  ],
  "aliases": [
    "FASTA sequence representation",
    "Benjamini-Hochberg multiple testing",
    "omics high-dimensional overfitting"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "stats-hypothesis-tests",
    "ml-leakage-pipelines",
    "linear algebra and regularized models"
  ],
  "related_entries": [
    "stats-hypothesis-tests",
    "ml-leakage-pipelines",
    "research-statistical-evaluation",
    "causal-inference-methods"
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
    ],
    "scikit-learn": [
      "1.9.0"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing",
      "url": "https://www.jstor.org/stable/2346101",
      "version": "JRSS-B 57(1):289-300 (1995)",
      "accessed_at": "2026-12-22",
      "kind": "peer-reviewed-research",
      "claims": [
        "Introduces the Benjamini-Hochberg step-up procedure controlling the expected false discovery rate (FDR) across large simultaneous hypothesis-testing families."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Biopython Documentation",
      "url": "https://biopython.org/wiki/Documentation",
      "version": "Online snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents standard FASTA/GenBank parsing and biological sequence utilities (external package not installed in this environment)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "NCBI BLAST (Basic Local Alignment Search Tool)",
      "url": "https://blast.ncbi.nlm.nih.gov/Blast.cgi",
      "version": "Online service snapshot (accessed 2026-12-22)",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Provides authoritative reference for sequence similarity search and homologous alignment workflows."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 with NumPy 2.5.1, SciPy 1.18.0, and scikit-learn 1.9.0; stdlib FASTA parser and synthetic omics matrix; Biopython referenced conceptually only."
  ],
  "verification_notes": "All three references verified HTTP 200 on 2026-12-22. Pure-Python FASTA parsing, k-mer frequency vectors, GC content, Hamming/Levenshtein edit distance, batch-effect detection, and Benjamini-Hochberg FDR control executed on CPU.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Bioinformatics and omics ML: sequences, k-mers, batch effects, and FDR control

## Summary

Bioinformatics and omics machine learning converts biological sequences (FASTA) into quantitative features such as k-mer frequencies, GC content, and edit distances while guarding against batch effects, severe $p \gg n$ overfitting, and inflated false discoveries via Benjamini-Hochberg FDR control.

## Definition

Biological sequences represent DNA/RNA over nucleotide alphabet $\Sigma = \{\mathrm{A}, \mathrm{C}, \mathrm{G}, \mathrm{T/U}\}$ or proteins over 20 amino acids, commonly exchanged in **FASTA** text format (header lines starting with `>` followed by wrapped sequence lines). **Omics** assays (transcriptomics/RNA-seq, proteomics, genomics) generate wide feature matrices $X \in \mathbb{R}^{n \times p}$ where the number of measured genes/variants $p$ ($10^3$–$10^6$) vastly exceeds sample size $n$ ($10^1$–$10^3$): the **$p \gg n$ regime**.

## Mathematical foundations

- **GC content**: Fraction of guanine and cytosine bases in DNA sequence $s$: $\mathrm{GC}(s) = \frac{\#\{\mathrm{G}, \mathrm{C}\}}{|s|}$, correlated with thermal stability, sequencing coverage bias, and species origin.
- **k-mer frequency vector**: Count all overlapping substrings of length $k$ across $s$ (producing up to $4^k$ DNA features) and normalize by $|s| - k + 1$ to obtain scale-invariant composition signatures.
- **Sequence distances**:
  - **Hamming distance** (equal-length strings): $d_H(a, b) = \sum_{i} \mathbb{I}[a_i \ne b_i]$.
  - **Levenshtein edit distance** (variable-length strings): minimum insertions, deletions, and substitutions via dynamic programming recurrence:
    $$D_{i,j} = \min\!\big(D_{i-1,j} + 1,\; D_{i,j-1} + 1,\; D_{i-1,j-1} + \mathbb{I}[a_i \ne b_j]\big)$$
- **Benjamini-Hochberg (BH) FDR control**: Given $m$ sorted p-values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$ and target false discovery rate $q \in (0, 1)$, find the largest index $k^*$ satisfying:

  $$p_{(k^*)} \le \frac{k^*}{m} q$$

  and reject all $H_{(1)}, \dots, H_{(k^*)}$. Adjusted **q-values** are $q_{(i)} = \min_{r \ge i} \min\!\left(1, \frac{m}{r} p_{(r)}\right)$. Under independence (or positive regression dependence), this bounds $E[\text{False Discoveries} / \max(1, \text{Total Rejections})] \le q$.

## Mechanism

In omics ML, **batch effects** (systematic non-biological shifts from sequencing lane, reagent kit, lab site, or processing day) frequently explain far more variance than true disease phenotypes. If batches correlate with case/control labels, classifiers memorize batch artifacts and collapse on external hospitals. Similarly, performing feature selection across all samples *before* cross-validation causes catastrophic **$p \gg n$ overfitting**, allowing pure Gaussian noise to score near-perfect CV AUC.

Standard domain ecosystems use **Biopython** (`SeqIO`, `Align`) for FASTA/GenBank I/O (referenced conceptually, not installed here) and **NCBI BLAST** for fast seed-and-extend homology search against reference sequence databases.

## When to use

- Classifying or clustering biological sequences (species barcoding, promoter detection, motif discovery) via alignment-free k-mer spectra or GC composition.
- Running differential-expression or GWAS screens testing thousands of features simultaneously where strict Bonferroni correction is too conservative and BH FDR offers a principled discovery-rate trade-off.

## When not to use

- Comparing deeply divergent homologs with complex insertions/rearrangements solely by raw Hamming distance (prefer BLAST or profile HMM alignment).
- Deploying clinical/diagnostic models validated only with random sample splits across mixed batches without external cohort or leave-batch-out validation.

## Implementation

The self-contained script parses a multi-record FASTA string with pure stdlib Python, computes GC content, normalized 2-mer frequencies, Hamming and Levenshtein distances, simulates a $p = 500, n = 60$ differential-expression test with 25 true signal genes, applies Benjamini-Hochberg FDR control at $q = 0.05$, and compares naive uncorrected vs BH false discovery proportions.

```python
import numpy as np
from scipy import stats


def parse_fasta(text: str) -> dict[str, str]:
    records: dict[str, str] = {}
    header = None
    chunks: list[str] = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records[header] = "".join(chunks).upper()
            header = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        records[header] = "".join(chunks).upper()
    return records


def gc_content(seq: str) -> float:
    return (seq.count("G") + seq.count("C")) / len(seq) if seq else 0.0


def kmer_freqs(seq: str, k: int = 2) -> dict[str, float]:
    bases = ("A", "C", "G", "T")
    vocab = [a + b for a in bases for b in bases] if k == 2 else []
    counts = {km: 0 for km in vocab}
    total = max(len(seq) - k + 1, 1)
    for i in range(len(seq) - k + 1):
        km = seq[i : i + k]
        counts[km] = counts.get(km, 0) + 1
    return {km: c / total for km, c in counts.items()}


def hamming(a: str, b: str) -> int:
    assert len(a) == len(b)
    return sum(ch1 != ch2 for ch1, ch2 in zip(a, b))


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def benjamini_hochberg(pvals: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    qvals_sorted = np.minimum.accumulate((m / np.arange(1, m + 1) * ranked)[::-1])[::-1]
    qvals_sorted = np.clip(qvals_sorted, 0.0, 1.0)
    qvals = np.empty(m, dtype=float)
    qvals[order] = qvals_sorted
    rejected = qvals <= q
    return rejected, qvals


fasta_sample = """>seq1 sample_a
ATGCGCTAGCGATCGATG
>seq2 sample_b
ATGCGTTAGCGATCGATA
>seq3 short_indel
ATGCGTAGCGATCGATG
"""
recs = parse_fasta(fasta_sample)
assert len(recs) == 3
gc1 = gc_content(recs["seq1"])
kf1 = kmer_freqs(recs["seq1"], k=2)
assert np.isclose(sum(kf1.values()), 1.0)
assert hamming(recs["seq1"], recs["seq2"]) == 2
assert edit_distance(recs["seq1"], recs["seq3"]) == 1

# High-dimensional differential testing (p=500 genes, n=60 samples, 25 true effects)
rng = np.random.default_rng(42)
n_per, p_genes, n_true = 30, 500, 25
x_ctrl = rng.normal(size=(n_per, p_genes))
x_case = rng.normal(size=(n_per, p_genes))
x_case[:, :n_true] += 1.25  # true biological signal

_, pvals = stats.ttest_ind(x_case, x_ctrl, axis=0, equal_var=True)
naive_rej = pvals <= 0.05
bh_rej, _ = benjamini_hochberg(pvals, q=0.05)

naive_fdr = float(naive_rej[n_true:].sum() / max(naive_rej.sum(), 1))
bh_fdr = float(bh_rej[n_true:].sum() / max(bh_rej.sum(), 1))
bh_power = float(bh_rej[:n_true].sum() / n_true)

assert naive_fdr > 0.30
assert bh_fdr < 0.15 and bh_power > 0.75

print(
    f"GC={gc1:.2f}, hamming={hamming(recs['seq1'], recs['seq2'])}, edit={edit_distance(recs['seq1'], recs['seq3'])}, "
    f"naive_FDP={naive_fdr:.2f}, BH_FDP={bh_fdr:.2f}, BH_power={bh_power:.2f}"
)
```

## Best practices

- Perform **batch-effect inspection** first using PCA/UMAP colored by sequencing lane, site, and date; balance experimental designs across batches whenever possible.
- Wrap scaling, batch correction, **and feature selection** strictly inside nested cross-validation folds (or use **leave-batch-out** / **leave-cohort-out** splits).
- Use strong regularization (L1/ElasticNet/L2 ridge) in $p \gg n$ models and check permutation baselines to verify signal beats chance.
- Always report BH-adjusted q-values (or family-wise error where appropriate), effect sizes (log fold-change), and sample sizes—not raw unadjusted p-values.

## Common mistakes

- **Pre-CV differential gene filtering**: Selecting the top-50 genes by t-test across all samples before cross-validation leaks test labels and fabricates high AUC on pure noise.
- **Unchecked homology leakage**: Splitting nearly identical protein/DNA sequences across train and test sets inflates sequence-classifier scores (cluster by sequence identity first).
- **Ignoring library-size normalization**: Comparing raw read counts directly across RNA-seq samples confounds expression with sequencing depth.
- **Reporting unadjusted p < 0.05 across 20,000 genes**: Produces roughly 1,000 false positives purely by chance under the null.

## Evaluation and validation

- Validate multiple-testing control with synthetic null simulations verifying empirical false discovery proportion stays near target $q$.
- Test biological generalization on independent external cohorts or hold-out batches rather than random subsamples.
- Pair classification metrics with calibration curves and biological sanity checks (known positive marker genes).

## Computational considerations

- Naive k-mer dictionaries explode as $|\Sigma|^k$ (e.g., $4^{10} \approx 10^6$ for DNA); use sparse vectors, rolling hashes (minimizers), or canonical k-mers (merging reverse complements).
- Dynamic-programming edit distance costs $O(|a||b|)$ time and $O(\min(|a|, |b|))$ rolling-row memory; banded alignment or BLAST seed filtering is required for chromosome-scale comparisons.

## References

- [Controlling the False Discovery Rate (Benjamini & Hochberg, 1995)](https://www.jstor.org/stable/2346101) — JRSS-B 57(1):289-300; accessed 2026-12-22.
- [Biopython Documentation](https://biopython.org/wiki/Documentation) — snapshot; accessed 2026-12-22.
- [NCBI BLAST](https://blast.ncbi.nlm.nih.gov/Blast.cgi) — snapshot; accessed 2026-12-22.

## Related entries

- `stats-hypothesis-tests`
- `ml-leakage-pipelines`
- `research-statistical-evaluation`
- `causal-inference-methods`
