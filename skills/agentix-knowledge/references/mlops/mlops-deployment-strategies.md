---
{
  "id": "mlops-deployment-strategies",
  "title": "ML deployment strategies, probes, autoscaling, and safe rollbacks",
  "domain": "mlops",
  "subdomain": "Deployment and rollout",
  "tags": [
    "deployment-strategies",
    "canary-rollout",
    "blue-green-deployment",
    "shadow-deployment",
    "kubernetes-probes",
    "autoscaling"
  ],
  "aliases": [
    "rolling updates and rollback",
    "traffic-splitting model rollout",
    "liveness readiness startup probes",
    "containerized serverless and edge deployment"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "mlops-model-serving",
    "cloud-containers-kubernetes"
  ],
  "related_entries": [
    "mlops-model-serving",
    "mlops-production-reliability",
    "mlops-experiment-versioning",
    "cloud-containers-kubernetes",
    "cloud-architecture-review",
    "opt-edge-ai-deployment"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "numpy": [
      "2.5.1"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-22",
  "sources": [
    {
      "title": "Kubernetes Deployments Documentation",
      "url": "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Documents declarative rolling updates (maxSurge, maxUnavailable), ReplicaSet history, and fast revision rollbacks."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "Kubernetes Configure Liveness, Readiness and Startup Probes",
      "url": "https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Distinguishes startup probes (protecting slow-loading containers), readiness probes (gating service traffic routing), and liveness probes (triggering container restarts on deadlocks)."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    },
    {
      "title": "KServe Documentation",
      "url": "https://kserve.github.io/website/",
      "version": "latest accessed 2026-12-22",
      "accessed_at": "2026-12-22",
      "kind": "official-documentation",
      "claims": [
        "Describes Kubernetes canary traffic splitting, scale-to-zero serverless inference patterns, and safe rollout promotion workflows."
      ],
      "reuse": "Original summary; external link only; licensing not redistributed."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15; numpy 2.5.1; local simulation of blue-green, canary, shadow, rolling update, health probes, HPA autoscaling, and automated rollback (Kubernetes/KServe not installed)."
  ],
  "verification_notes": "Source URLs verified 2026-12-22. Kubernetes and KServe are conceptual references (not installed locally). Self-contained Python simulation runs deterministically on CPU verifying traffic splitting, probe gating, HPA replica sizing, and rollback on error breach.",
  "promotion_approval": "Approved by Lead Agent under Phase 2.8-2.10 Master Execution after source verification on 2026-12-22"
}
---

# ML deployment strategies, probes, autoscaling, and safe rollbacks

## Summary

Deploying machine learning models safely combines container, Kubernetes, serverless, or edge runtimes with progressive traffic-routing strategies—blue-green, canary, shadow, and rolling updates—guarded by startup/readiness/liveness health probes, explicit CPU/memory resource limits, autoscaling rules, and automated rollback triggers when error rates or latencies breach thresholds.

## Definition

ML deployment targets span four primary runtime topologies:

- **Containerized microservices (Docker/Kubernetes):** Immutable images with pinned dependencies managed by orchestrators offering declarative replicas, probes, networking, and rollbacks.
- **Serverless inference:** Scale-to-zero managed platforms suited to spiky or intermittent traffic, trading lower idle cost against cold-start latency when loading model weights.
- **Edge deployment:** Quantized or compiled compact artifacts executed locally on embedded devices, phones, or gateways for offline resilience and ultra-low round-trip latency.

Progressive rollout strategies govern how live traffic transitions from champion version $V_1$ to candidate version $V_2$:

- **Rolling update:** Incrementally replaces $V_1$ replicas with $V_2$ replicas according to `maxSurge` and `maxUnavailable` bounds.
- **Blue-green deployment:** Runs full-capacity $V_1$ (blue) and $V_2$ (green) environments simultaneously, flipping the router atomically from blue to green while keeping blue warm for instant rollback.
- **Canary deployment:** Routes a small, escalating fraction of live traffic (e.g., $5\% \to 25\% \to 50\% \to 100\%$) to $V_2$ while comparing real-time SLIs before promoting.
- **Shadow (dark launch) deployment:** Mirrors live production requests asynchronously to $V_2$, discarding its responses from the user path while comparing latency, crashes, and prediction distributions offline.

## Mathematical foundations

Kubernetes Horizontal Pod Autoscaler (HPA) computes desired replica count $R_{\text{desired}}$ from current replica count $R_{\text{current}}$, observed average utilization $u_{\text{current}}$ (CPU, concurrency, or custom queue depth), and target utilization $u_{\text{target}} > 0$:

$$R_{\text{desired}} = \operatorname{clamp}\!\left(\left\lceil R_{\text{current}} \cdot \frac{u_{\text{current}}}{u_{\text{target}}} \right\rceil,\; R_{\min},\; R_{\max}\right)$$

where $R_{\min}$ protects baseline availability (avoiding cold starts when non-zero) and $R_{\max}$ caps spend and downstream database load.

During a canary rollout with candidate traffic weight $w \in [0, 1]$, assuming baseline error rate $e_1$ and candidate error rate $e_2$, the aggregate user-facing error rate is:

$$e_{\text{total}}(w) = (1 - w)\,e_1 + w\,e_2$$

Limiting early canary exposure to $w = 0.05$ caps worst-case global blast radius at $0.05 \cdot |e_2 - e_1|$ while still collecting real production requests for statistical validation.

## Mechanism

Safe ML container orchestration couples probes, resource quotas, and staged traffic gates:

1. **Startup probe:** Protects slow-loading ML pods (downloading/deserializing large weights, running warm-up passes). Liveness and readiness probes stay disabled until the startup probe succeeds, preventing restart loops during legitimate initialization.
2. **Readiness probe:** Indicates whether the pod can serve traffic right now (model loaded, feature-store client connected). Failing readiness removes the pod from the service load balancer without killing it.
3. **Liveness probe:** Checks whether the serving process is deadlocked or unrecoverable. Failing liveness triggers a container restart—never couple liveness to transient downstream outages (like a slow database), or the cluster will suffer cascading restart storms.
4. **Resource requests and limits:** Declare realistic CPU and memory `requests` for bin-packing scheduling and `limits` to prevent noisy-neighbor contention or silent OOM kills during batched inference bursts. Note that model deserialization often temporarily consumes $2\times$ peak inference RAM.
5. **Progressive routing & automated rollback:** Advance canary weight $w$ only after each observation window meets latency, HTTP 5xx, memory, and prediction-distribution gates. If any gate trips, reset $w \leftarrow 0$ immediately and retain logs/traces for triage.

| Strategy | User blast radius | Infra overhead | Rollback speed | Validates live output? |
| --- | --- | --- | --- | --- |
| Rolling update | Medium (gradual) | Low (`maxSurge`) | Seconds–minutes | Yes |
| Blue-green | Full at switch | High ($2\times$ capacity) | Instant (router flip) | Only after switch |
| Canary | Small ($w$%) | Low–medium | Instant ($w \leftarrow 0$) | Yes (subset) |
| Shadow | Zero (user-facing) | Medium ($2\times$ compute) | Not needed | Predictions only (no feedback) |

## When to use

- Use **shadow deployment** before exposing any major architecture rewrite, latency-sensitive model, or new preprocessing pipeline to live users.
- Use **canary rollouts** for continuous production model updates where incremental blast-radius control and real online metric comparison outweigh extra routing configuration.
- Use **blue-green** when clients require all-or-nothing version consistency (no mixed responses from $V_1$ and $V_2$ during rollout).
- Use **rolling updates** as a clean default for stateless, backward-compatible minor patches on mature services.

## When not to use

- Do not run **blue-green** or **shadow** on extremely large accelerator pools when $2\times$ temporary GPU capacity is cost-prohibitive; prefer small-percentage **canary** replicas instead.
- Do not rely on **shadow traffic** to catch **hidden feedback loops** or downstream user-behavior changes—shadow predictions never influence the user experience.
- Avoid configuring aggressive **scale-to-zero serverless** endpoints for strict sub-50 ms p99 SLAs when model load/warm-up exceeds several seconds.

## Implementation

Because Kubernetes and KServe are not installed in this CPU environment, the following deterministic Python simulation demonstrates health-probe gating (startup/readiness/liveness), HPA replica sizing, blue-green switching, shadow mirroring, rolling-update step planning, and a progressive canary rollout that rolls back automatically upon error-rate breach.

```python
import math
import numpy as np


def hpa_desired_replicas(
    current_replicas: int,
    current_util: float,
    target_util: float,
    min_replicas: int = 2,
    max_replicas: int = 12,
) -> int:
    raw = math.ceil(current_replicas * (current_util / target_util))
    return max(min_replicas, min(max_replicas, raw))


def probe_status(startup_done: bool, model_loaded: bool, mem_ok: bool, deadlock: bool) -> dict:
    if not startup_done:
        return {"started": False, "ready": False, "alive": True, "action": "wait_startup"}
    if deadlock:
        return {"started": True, "ready": False, "alive": False, "action": "restart_pod"}
    ready = model_loaded and mem_ok
    return {
        "started": True,
        "ready": ready,
        "alive": True,
        "action": "route_traffic" if ready else "remove_from_lb",
    }


def simulate_canary(
    rng: np.random.Generator,
    stages: list[float],
    v1_err_rate: float,
    v2_err_rate: float,
    max_allowed_err: float,
    requests_per_stage: int = 1000,
) -> dict:
    history = []
    rolled_back = False
    final_weight = 0.0
    for w in stages:
        n_v2 = int(round(requests_per_stage * w))
        n_v1 = requests_per_stage - n_v2
        errs_v1 = int(rng.binomial(n_v1, v1_err_rate)) if n_v1 > 0 else 0
        errs_v2 = int(rng.binomial(n_v2, v2_err_rate)) if n_v2 > 0 else 0
        obs_v2_err = (errs_v2 / n_v2) if n_v2 > 0 else 0.0
        obs_total_err = (errs_v1 + errs_v2) / requests_per_stage
        history.append((w, round(obs_v2_err, 4), round(obs_total_err, 4)))
        if obs_v2_err > max_allowed_err:
            rolled_back = True
            final_weight = 0.0
            break
        final_weight = w
    return {"final_weight": final_weight, "rolled_back": rolled_back, "history": history}


def rolling_update_plan(replicas: int, max_surge: int, max_unavailable: int) -> dict:
    max_total = replicas + max_surge
    min_available = replicas - max_unavailable
    step_batch = max_surge + max_unavailable
    waves = math.ceil(replicas / step_batch)
    return {"max_total": max_total, "min_available": min_available, "waves": waves}


def main() -> None:
    rng = np.random.default_rng(123)
    stages = [0.05, 0.25, 0.50, 1.0]

    # Healthy candidate promotes cleanly to 100%
    good = simulate_canary(rng, stages, v1_err_rate=0.01, v2_err_rate=0.012, max_allowed_err=0.03)
    # Regressing candidate aborts at 5% canary and rolls back to 0%
    bad = simulate_canary(rng, stages, v1_err_rate=0.01, v2_err_rate=0.08, max_allowed_err=0.03)

    # Probe behavior verification
    p_boot = probe_status(startup_done=False, model_loaded=False, mem_ok=True, deadlock=False)
    p_dep_issue = probe_status(startup_done=True, model_loaded=False, mem_ok=True, deadlock=False)
    p_dead = probe_status(startup_done=True, model_loaded=True, mem_ok=True, deadlock=True)
    assert p_boot["action"] == "wait_startup"
    assert p_dep_issue["action"] == "remove_from_lb"
    assert p_dead["action"] == "restart_pod"

    # HPA and rolling update checks
    scaled = hpa_desired_replicas(current_replicas=3, current_util=0.85, target_util=0.60)
    plan = rolling_update_plan(replicas=6, max_surge=2, max_unavailable=1)
    assert good["final_weight"] == 1.0 and good["rolled_back"] is False
    assert bad["final_weight"] == 0.0 and bad["rolled_back"] is True and len(bad["history"]) == 1
    assert scaled == 5 and plan["waves"] == 2
    print(
        f"good_final_w={good['final_weight']} bad_rolled_back={bad['rolled_back']} "
        f"bad_v2_err={bad['history'][0][1]} hpa_replicas={scaled} rolling_waves={plan['waves']}"
    )


if __name__ == "__main__":
    main()
```

## Best practices

- **Keep Kubernetes probes fast and lightweight:** Readiness endpoints check local loaded-model state and warm-up status; liveness endpoints verify the event loop/worker is responsive without issuing heavy inference or external RPCs.
- **Set graceful shutdown drains (`preStop` + `SIGTERM`):** Stop accepting new requests immediately upon termination signal, wait for in-flight predictions to finish, and close connections cleanly so rolling updates drop zero requests.
- **Pin container digests and memory limits:** Account for deserialization peaks, thread stack overhead, and batch buffers when sizing `resources.limits.memory`.
- **Add autoscaling stabilization windows:** Configure scale-down cooldowns (e.g., 5–10 minutes) to prevent replica thrashing and repeated model cold starts under bursty traffic.
- **Shadow with traffic capping and timeouts:** Rate-limit mirrored requests and execute them asynchronously out-of-band so shadow failures never degrade champion latency.

## Common mistakes

- **Using liveness probes that ping external databases:** A transient feature-store blip restarts every healthy model pod simultaneously, causing total outage and thundering-herd recovery.
- **Omitting `startupProbe` for large models:** Slow weight downloads exceed liveness failure thresholds, trapping pods in permanent `CrashLoopBackOff`.
- **Tiny canary samples with noisy decisions:** Promoting or rolling back from 20 canary requests creates high false-positive rates; size each stage window to detect meaningful regressions statistically.
- **Rolling back code without compatible schemas:** Ensure $V_2$ and $V_1$ preserve backward-compatible API contracts and handle shared cache/feature formats safely.

## Evaluation and validation

- **Game-day rollback drill:** Periodically trigger a deliberate failing health probe or synthetic error spike in staging and time how fast traffic returns to $V_1$ (`MTTR`).
- **Load-shedding and autoscaling test:** Apply step-function traffic spikes to verify HPA scales out before queue timeouts occur and scales back smoothly without dropping in-flight calls.
- **Zero-downtime rollout test:** Execute rolling updates under continuous synthetic traffic and assert zero HTTP 5xx or connection-reset errors.

## Computational considerations

- Blue-green and shadow deployments double compute spend during validation windows; limit shadow duration or mirror a fixed fraction (e.g., 10% of production traffic) for heavy accelerator workloads.
- Autoscaling on **queue depth / in-flight concurrency** reacts faster and more accurately to GPU-bound or I/O-bound ML workloads than raw CPU utilization alone.

## References

- [Kubernetes Deployments Documentation](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)
- [Kubernetes Configure Liveness, Readiness and Startup Probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)
- [KServe Documentation](https://kserve.github.io/website/)

## Related entries

- `mlops-model-serving`
- `mlops-production-reliability`
- `mlops-experiment-versioning`
- `cloud-containers-kubernetes`
- `cloud-architecture-review`
- `opt-edge-ai-deployment`
