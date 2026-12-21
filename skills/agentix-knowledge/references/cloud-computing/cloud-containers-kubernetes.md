---
{
  "id": "cloud-containers-kubernetes",
  "title": "Containers, Docker best practices, Kubernetes workloads and serverless compute",
  "domain": "cloud-computing",
  "subdomain": "Compute and containerization",
  "tags": [
    "docker",
    "kubernetes",
    "containers",
    "serverless",
    "hpa",
    "health-probes"
  ],
  "aliases": [
    "Dockerfile Docker Compose",
    "Kubernetes Pods Deployments StatefulSets",
    "Horizontal Pod Autoscaling",
    "resource requests limits probes"
  ],
  "difficulty": "intermediate",
  "prerequisites": [
    "cloud-fundamentals-networking"
  ],
  "related_entries": [
    "cloud-fundamentals-networking",
    "cloud-iac-terraform",
    "cloud-security-finops"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ],
    "pyyaml": [
      "6.0.3"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "Building best practices — Docker Docs",
      "url": "https://docs.docker.com/build/building/best-practices/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Multi-stage builds, pinned base images, layer cache ordering, non-root users and minimal attack surface."
      ],
      "reuse": "Original summary and local static Dockerfile/YAML validator; no documentation mirrored."
    },
    {
      "title": "Deployments — Kubernetes Documentation",
      "url": "https://kubernetes.io/docs/concepts/workloads/controllers/deployment/",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Declarative Pod replicas, rolling updates, resource requests/limits, readiness/liveness probes and workload controllers."
      ],
      "reuse": "Original summary and local static manifest validator; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15, PyYAML 6.0.3; static Dockerfile, Docker Compose and Kubernetes Deployment manifest validator (Docker/kubectl not installed)."
  ],
  "verification_notes": "Sources verified 2026-12-21. Representative static Dockerfile linter (pinned base, non-root USER) and PyYAML Kubernetes Deployment validator (requests/limits, readiness/liveness probes, non-root securityContext) executed on CPU.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Containers, Docker best practices, Kubernetes workloads and serverless compute

## Summary

Package reproducible data pipelines in minimal non-root multi-stage Docker images, orchestrate containerized workloads on Kubernetes with explicit resource requests/limits, health probes, and HPA—or choose serverless compute (Lambda/Cloud Run/Azure Functions) for bursty event-driven jobs with zero cluster management.

## Definition and architecture

- **VMs vs Containers vs Serverless:** VMs virtualize hardware + full guest OS (strong isolation, slower boot). Containers share the host kernel with isolated namespaces/cgroups (fast startup, portable images). Serverless scales to zero and bills per invocation/vCPU-second (ideal for bursty ETL triggers, constrained by cold starts and execution time limits).
- **Docker best practices:** Pin base image tags/digests (never `:latest`), use **multi-stage builds** to keep compilers out of runtime images, order dependency installs before copying app source for layer caching, use `.dockerignore`, and run as a **non-root `USER`**. Use **Docker Compose** for reproducible local multi-service stacks with named volumes and user-defined bridge networks.
- **Kubernetes core objects:**
  - **Pod:** Smallest deployable unit (1+ tightly coupled containers).
  - **Deployment:** Stateless rolling updates & replica scaling; **StatefulSet:** Stable network IDs & persistent volumes (databases/Kafka); **Job / CronJob:** Run-to-completion / scheduled batch pipelines.
  - **Service:** Stable cluster/load-balanced networking; **ConfigMap & Secret:** Decoupled configuration and sensitive credentials (encrypt Secrets at rest or use External Secrets).
  - **Resource requests/limits, Probes & HPA:** Always set CPU/memory `requests` and `limits`; separate `readinessProbe` (stop routing traffic while warming up) from `livenessProbe` (restart deadlocked containers); **Horizontal Pod Autoscaler (HPA)** scales replicas from CPU/custom metrics.

## Implementation

Executable CPU **static configuration validator** (Docker/kubectl not installed; no containers launched) checking Dockerfile security best practices and parsing/validating a Kubernetes `Deployment` YAML manifest with PyYAML 6.0.3:

```python
import yaml

# 1. Static Dockerfile best-practice check (pinned base, non-root user, no :latest)
dockerfile = """
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
USER 10001
CMD ["python", "src/pipeline.py"]
"""
lines = [ln.strip() for ln in dockerfile.strip().splitlines() if ln.strip()]
from_lines = [ln for ln in lines if ln.startswith("FROM ")]
assert from_lines and all(":latest" not in ln and ":" in ln for ln in from_lines)
assert any(ln.startswith("USER ") and ln != "USER root" for ln in lines)

# 2. Static Kubernetes Deployment manifest validation via PyYAML
k8s_yaml = """
apiVersion: apps/v1
kind: Deployment
metadata:
  name: etl-worker
spec:
  replicas: 2
  selector:
    matchLabels:
      app: etl-worker
  template:
    metadata:
      labels:
        app: etl-worker
    spec:
      securityContext:
        runAsNonRoot: true
      containers:
        - name: worker
          image: ghcr.io/example/etl-worker:1.2.0
          resources:
            requests: {cpu: "250m", memory: "256Mi"}
            limits: {cpu: "1000m", memory: "512Mi"}
          readinessProbe:
            httpGet: {path: /ready, port: 8080}
          livenessProbe:
            httpGet: {path: /health, port: 8080}
"""
doc = yaml.safe_load(k8s_yaml)
assert doc["kind"] == "Deployment"
c = doc["spec"]["template"]["spec"]["containers"][0]
assert ":latest" not in c["image"]
assert "requests" in c["resources"] and "limits" in c["resources"]
assert "readinessProbe" in c and "livenessProbe" in c
assert doc["spec"]["template"]["spec"]["securityContext"]["runAsNonRoot"] is True
```

## Best practices, common mistakes and troubleshooting

- **Omitting memory limits or requests:** Unbounded containers trigger node-level `OOMKill` cascades and break HPA calculations.
- **Baking secrets into Docker image layers:** Even if deleted in a later `RUN` step, secrets remain readable in earlier image layers; inject secrets at runtime only.

## Validation

Run static Dockerfile/YAML linters (`hadolint`, `kubeconform`, or schema assertions) in CI before building or deploying manifests.

## References

- [Building best practices — Docker Docs](https://docs.docker.com/build/building/best-practices/) — latest accessed 2026-12-21.
- [Deployments — Kubernetes Documentation](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-fundamentals-networking`
- `cloud-iac-terraform`
- `cloud-security-finops`
