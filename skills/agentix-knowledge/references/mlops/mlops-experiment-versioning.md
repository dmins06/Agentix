---
{
  "id": "mlops-experiment-versioning",
  "title": "Experiment tracking, dataset and model versioning, registries, and model cards",
  "domain": "mlops",
  "subdomain": "Experimentation and registries",
  "tags": [
    "experiment-tracking",
    "model-registry",
    "dataset-versioning",
    "mlflow",
    "dvc",
    "model-cards",
    "reproducibility"
  ],
  "aliases": [
    "SHA-256 artifact fingerprinting",
    "MLflow tracking and registry",
    "DVC data versioning",
    "model promotion and rollback"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "ml-cross-validation",
    "se-git-cicd-reproducible-builds"
  ],
  "related_entries": [
    "mlops-lifecycle-governance",
    "mlops-feature-stores",
    "mlops-deployment-strategies",
    "se-git-cicd-reproducible-builds",
    "de-quality-governance",
    "safety-security-responsible-ai"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "MLflow Documentation",
      "url": "https://mlflow.org/docs/latest/index.html",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents MLflow Tracking for logging parameters, metrics, tags, and artifacts, alongside the MLflow Model Registry for versioning, stage/alias management, and lineage."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "DVC (Data Version Control) Repository and Documentation",
      "url": "https://github.com/treeverse/dvc",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "maintainer-source",
      "claims": [
        "Implements Git-integrated dataset and pipeline versioning by storing lightweight content-addressed metadata pointers in Git while keeping large artifacts in remote object storage."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Model Cards for Model Reporting (Mitchell et al., 2018)",
      "url": "https://arxiv.org/abs/1810.03993",
      "version": "arXiv:1810.03993",
      "accessed_at": "2026-12-22",
      "kind": "original-research-preprint",
      "claims": [
        "Defines structured model reporting sections covering model details, intended use, factors, metrics, evaluation data, training data, quantitative analyses, and caveats."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library; local simulation of experiment tracking, SHA-256 fingerprinting, model registry promotion, model card generation, and rollback (MLflow/DVC not installed)."
  ],
  "verification_notes": "Source URLs verified 2026-12-22. MLflow and DVC are conceptual references only (not installed locally). Self-contained stdlib simulation executes deterministically on CPU verifying SHA-256 fingerprints, promotion gates, model card fields, and rollback.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# Experiment tracking, dataset and model versioning, registries, and model cards

## Summary

Reliable ML iteration requires systematically logging experiment runs (code commit, hyperparameters, metrics, environment, artifacts), content-addressing large datasets and binaries via cryptographic fingerprints, promoting validated candidates through a governed model registry with standardized model cards, and retaining immutable previous versions for rapid rollback.

## Definition

Four complementary systems make ML development reproducible and auditable:

- **Experiment tracking:** A structured ledger recording each training run's inputs (code commit, config, seed, dataset digest), outputs (loss curves, validation metrics, plots), and serialized artifacts. Conceptual frameworks include **MLflow Tracking**, **Weights & Biases (W&B)**, and **TensorBoard** (with TensorBoard focused primarily on scalar/histogram/graph visualization over event files).
- **Dataset versioning:** Pointer-based tracking of immutable dataset snapshots stored in object storage rather than Git history. **DVC** commits small `.dvc` pointer files (containing hashes, sizes, and paths) alongside source code so checking out a Git commit resolves the exact training dataset.
- **Model registry:** A central catalog mapping logical model names to immutable numbered versions, lifecycle aliases (such as `staging`, `champion`, `archived`), lineage links back to tracking runs, and approval metadata.
- **Model card:** A concise structured artifact attached to each registered model version summarizing intended use, limitations, subgroup metrics, provenance, and evaluation protocols.

## Mathematical foundations

Content-addressed versioning relies on a cryptographic hash function $H : \{0, 1\}^* \to \{0, 1\}^{256}$ (SHA-256). Given a serialized byte sequence $B$ representing a dataset manifest, canonical configuration JSON, or model weights, its immutable fingerprint is:

$$h(B) = H(B)$$

For a composite experiment run composed of canonical code revision $c$, sorted hyperparameter specification $\theta$, dataset fingerprint $h_D$, and serialized model artifact fingerprint $h_M$, the composite lineage identifier is:

$$h_{\text{run}} = H\!\left(c \,\|\, \text{canon}(\theta) \,\|\, h_D \,\|\, h_M\right)$$

where $\|$ denotes unambiguous delimited concatenation and $\text{canon}(\cdot)$ enforces deterministic key ordering and formatting (e.g., UTF-8 JSON with sorted keys and no insignificant whitespace). Under collision resistance, two runs sharing $h_{\text{run}}$ are guaranteed (up to negligible probability $\approx 2^{-128}$ under birthday bounds) to represent identical inputs and outputs.

## Mechanism

A typical end-to-end versioning and promotion workflow connects Git, object storage, the tracking server, and the model registry:

1. **Snapshot inputs:** Serialize the dataset manifest and compute SHA-256 hashes of every partition or file. Store binary artifacts in immutable remote object storage keyed by hash (the conceptual DVC model), committing only the lightweight manifest pointer to Git.
2. **Execute tracked run:** Launch training from a clean Git commit with a fixed seed. Log hyperparameters, framework versions, hardware metadata, per-epoch/per-fold metrics, and output model weights to the tracker (the conceptual MLflow/W&B/TensorBoard pattern).
3. **Register immutable version:** Attach the run ID, `h_D`, `h_M`, input/output schema signature, and a structured model card to a new monotonic registry version (e.g., `fraud-clf:v2`). Never overwrite an existing version's weights or digest in place.
4. **Promote via alias:** Use mutable deployment aliases (`champion`, `challenger`, `previous_champion`) pointing to immutable versions. Promotion compares the challenger's validation metrics and slice gates against the current champion.
5. **Rollback instantaneously:** If post-deployment errors or regressions occur, repoint the `champion` alias back to the retained `previous_champion` version (`v1`) and verify its SHA-256 integrity before serving traffic.

Comparing common tracking platforms conceptually:

| Tool concept | Primary strength | Dataset pointers | Model registry | Typical storage model |
| --- | --- | --- | --- | --- |
| MLflow | Open-source tracking, packaging, registry | Via external/logged metadata | Built-in with aliases | SQL backend + object store |
| DVC | Git-native data/pipeline DAG versioning | Native `.dvc` MD5/SHA pointers | Via Git tags/MLEM patterns | Remote S3/GCS/SSH cache |
| W&B | Hosted collaborative dashboards & sweeps | Artifacts with lineage | Built-in registry | Managed or self-hosted server |
| TensorBoard | Lightweight training curves & profiling | None natively | None | Local/cloud event log files |

## When to use

- Apply full experiment tracking and registry aliases whenever models are compared across teams, iterated over weeks, or promoted into shared production services.
- Use content-addressed dataset manifests (SHA-256 / DVC-style pointers) whenever training sets exceed a few megabytes, evolve over time, or must satisfy audit reproduction requirements.
- Attach model cards at registration time for every model consuming sensitive attributes or affecting customer outcomes.

## When not to use

- Do not commit large raw datasets, checkpoints, or binary embeddings directly into Git history; doing so bloats clones permanently and breaks developer workflows.
- Avoid standing up distributed tracking servers with object-store replication for single-afternoon coursework or throwaway benchmarks where a structured local JSON log suffices.
- Do not rely solely on visual dashboards (like TensorBoard event plots) as a system of record for production lineage—they lack immutable artifact signatures, approvals, and stage transitions.

## Implementation

Because MLflow, W&B, TensorBoard, and DVC are not installed in this CPU environment, the following self-contained stdlib simulation models their core mechanics: canonical SHA-256 fingerprinting of datasets/configs/models, an immutable run tracker, a model registry with alias promotion and model card generation, and integrity-checked rollback.

```python
import hashlib
import json


def sha256_canonical(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class LocalRegistrySimulation:
    def __init__(self) -> None:
        self.runs: dict[str, dict] = {}
        self.versions: dict[str, dict] = {}
        self.aliases: dict[str, str] = {}
        self._counter = 0

    def log_run(self, git_commit: str, dataset_rows: list[dict], params: dict, metrics: dict, weights: list[float]) -> str:
        ds_hash = sha256_canonical(dataset_rows)
        cfg_hash = sha256_canonical(params)
        model_hash = sha256_canonical(weights)
        run_id = sha256_canonical(
            {"commit": git_commit, "ds": ds_hash, "cfg": cfg_hash, "model": model_hash}
        )[:16]
        self.runs[run_id] = {
            "run_id": run_id,
            "git_commit": git_commit,
            "dataset_sha256": ds_hash,
            "config_sha256": cfg_hash,
            "model_sha256": model_hash,
            "params": dict(params),
            "metrics": dict(metrics),
        }
        return run_id

    def register_model(self, name: str, run_id: str, intended_use: str, limitations: str) -> str:
        if run_id not in self.runs:
            raise KeyError(f"Unknown run_id: {run_id}")
        self._counter += 1
        version = f"{name}:v{self._counter}"
        run = self.runs[run_id]
        model_card = {
            "model_version": version,
            "intended_use": intended_use,
            "limitations": limitations,
            "metrics": run["metrics"],
            "dataset_sha256": run["dataset_sha256"],
            "model_sha256": run["model_sha256"],
            "git_commit": run["git_commit"],
        }
        self.versions[version] = {"run_id": run_id, "card": model_card}
        return version

    def promote(self, version: str, min_f1: float) -> bool:
        card = self.versions[version]["card"]
        if card["metrics"]["f1"] < min_f1:
            return False
        if "champion" in self.aliases:
            self.aliases["previous_champion"] = self.aliases["champion"]
        self.aliases["champion"] = version
        return True

    def rollback(self, expected_sha256: str) -> str:
        target = self.aliases["previous_champion"]
        actual_sha = self.versions[target]["card"]["model_sha256"]
        if actual_sha != expected_sha256:
            raise ValueError("Integrity check failed during rollback")
        self.aliases["champion"] = target
        return target


def main() -> None:
    reg = LocalRegistrySimulation()
    ds_v1 = [{"id": 1, "x": 0.2, "y": 0}, {"id": 2, "x": 0.9, "y": 1}]
    ds_v2 = ds_v1 + [{"id": 3, "x": 0.7, "y": 1}]

    r1 = reg.log_run("a1b2c3", ds_v1, {"lr": 0.01, "seed": 42}, {"f1": 0.82}, [0.12, -0.45])
    r1_repeat = reg.log_run("a1b2c3", ds_v1, {"seed": 42, "lr": 0.01}, {"f1": 0.82}, [0.12, -0.45])
    assert r1 == r1_repeat

    r2 = reg.log_run("d4e5f6", ds_v2, {"lr": 0.005, "seed": 42}, {"f1": 0.86}, [0.19, -0.39])
    r3_bad = reg.log_run("d4e5f6", ds_v2, {"lr": 0.5, "seed": 42}, {"f1": 0.61}, [1.4, -2.1])

    v1 = reg.register_model("churn-clf", r1, "Retention risk scoring", "Trained on Q1 cohort only")
    v2 = reg.register_model("churn-clf", r2, "Retention risk scoring", "Requires active billing history")
    v3 = reg.register_model("churn-clf", r3_bad, "Retention risk scoring", "Unstable high learning rate")

    assert reg.promote(v1, min_f1=0.80) is True
    assert reg.promote(v2, min_f1=0.80) is True
    assert reg.promote(v3, min_f1=0.80) is False
    assert reg.aliases["champion"] == v2

    v1_sha = reg.versions[v1]["card"]["model_sha256"]
    rolled_back_to = reg.rollback(expected_sha256=v1_sha)
    assert rolled_back_to == v1 and reg.aliases["champion"] == v1
    print(
        f"deterministic_run_id={r1} promoted={v2} rejected={v3} "
        f"rolled_back_to={rolled_back_to} sha_prefix={v1_sha[:12]}"
    )


if __name__ == "__main__":
    main()
```

## Best practices

- **Fingerprint everything required to rebuild:** Hash dataset manifests, preprocessing configs, tokenizers/encoders, and serialized weights—not only the `.py` training script.
- **Keep registry versions immutable:** Never mutate weights or metrics under an existing version identifier; fix issues by registering a new version and advancing aliases.
- **Automate model card population:** Populate metrics, subgroup breakdowns, Git commit hashes, and dataset fingerprints directly from the tracking run so documentation cannot drift from reality.
- **Test rollback paths periodically:** Keep the `previous_champion` artifact hot and verify its checksum and schema compatibility during staging releases.
- **Avoid dirty working trees for promoted runs:** Block registry promotion when a run originated from uncommitted local changes.

## Common mistakes

- **Using "latest" tags in production:** Deploying `model:latest` breaks reproducibility and obscures which version was active during an incident.
- **Non-canonical hashing:** Serializing dictionaries without sorted keys or hashing raw floating-point prints across platforms produces spurious hash mismatches.
- **Logging only final aggregate metrics:** Dropping per-fold scores, slice metrics, or validation confusion matrices makes regression triage impossible after a bad release.
- **Deleting old dataset snapshots prematurely:** Retaining model weights while garbage-collecting their source dataset prevents legal audits, error reproduction, and fair retraining comparisons.

## Evaluation and validation

- **Reproducibility test:** Re-run a registered training spec from its pinned Git commit, dataset hash, and seed; verify output metrics agree within expected floating-point/nondeterminism tolerances.
- **Integrity check on load:** Validate the serving artifact's SHA-256 hash against the registry record at container startup before marking the service ready.
- **Lineage query test:** Given any production prediction ID, confirm you can trace backward to model version → run ID → dataset digest → code commit in seconds.

## Computational considerations

- Streaming SHA-256 computation reads files in fixed chunks (e.g., 1–8 MiB), requiring $O(1)$ RAM and $O(|B|)$ CPU time; modern CPUs hash gigabytes per second, far faster than network transfer.
- For multi-terabyte datasets, avoid rehashing unchanged files by hashing partitioned immutable manifests (storing per-partition hashes and hashing the sorted manifest list).
- Lifecycle retention policies should tier cold artifact weights from hot SSD/standard buckets to archival object storage while keeping lightweight run metadata and model cards permanently searchable.

## References

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [DVC (Data Version Control) Repository and Documentation](https://github.com/treeverse/dvc)
- [Model Cards for Model Reporting (Mitchell et al., 2018)](https://arxiv.org/abs/1810.03993)

## Related entries

- `mlops-lifecycle-governance`
- `mlops-feature-stores`
- `mlops-deployment-strategies`
- `se-git-cicd-reproducible-builds`
- `de-quality-governance`
- `safety-security-responsible-ai`
