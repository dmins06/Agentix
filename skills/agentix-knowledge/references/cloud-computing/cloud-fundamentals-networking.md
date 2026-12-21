---
{
  "id": "cloud-fundamentals-networking",
  "title": "Service models, regions, availability zones and VPC networking",
  "domain": "cloud-computing",
  "subdomain": "Cloud fundamentals and networking",
  "tags": [
    "iaas-paas-saas",
    "vpc",
    "subnets",
    "nat-gateway",
    "private-endpoints",
    "tls"
  ],
  "aliases": [
    "IaaS PaaS SaaS shared responsibility",
    "VPC public private subnets",
    "security groups load balancers",
    "regions and availability zones"
  ],
  "difficulty": "beginner",
  "prerequisites": [
    "cloud-architecture-review"
  ],
  "related_entries": [
    "cloud-architecture-review",
    "cloud-security-finops",
    "cloud-containers-kubernetes"
  ],
  "technology_versions": {
    "python": [
      "3.13.15"
    ]
  },
  "verification_status": "verified",
  "last_verified": "2026-12-21",
  "sources": [
    {
      "title": "AWS Well-Architected Framework",
      "url": "https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html",
      "version": "latest accessed 2026-12-21",
      "accessed_at": "2026-12-21",
      "kind": "official-documentation",
      "claims": [
        "Shared responsibility model, multi-AZ fault isolation, VPC network segmentation, private endpoints and TLS in transit."
      ],
      "reuse": "Original summary and local CIDR subnet validator; no documentation mirrored."
    }
  ],
  "environment": [
    "CPU; Python 3.13.15 standard library (ipaddress); static VPC CIDR non-overlap and subnet isolation validator (no infrastructure deployed)."
  ],
  "verification_notes": "Source verified 2026-12-21. Representative Python ipaddress VPC CIDR subnetting and route-table isolation check executed on CPU; static validation only.",
  "promotion_approval": "User Phase 2.6 brief authorizes source-verified data infrastructure entries; human acceptance pending."
}
---

# Service models, regions, availability zones and VPC networking

## Summary

Design resilient network topologies using regions and multi-AZ isolation, match IaaS/PaaS/SaaS responsibility boundaries to team capacity, and isolate data stores inside private VPC subnets behind load balancers, NAT gateways, security groups, TLS, and private service endpoints.

## Definition and architecture

- **Service & deployment models:** **IaaS** (VMs, disks, VPCs — you patch OS/runtime), **PaaS** (managed DBs, Cloud Run, App Service — provider patches OS/runtime), **SaaS** (managed applications). Public, Private, Hybrid, and Multi-cloud trade off operational simplicity against regulatory residency and lock-in.
- **Shared Responsibility Model:** The provider secures security *of* the infrastructure (physical datacenters, hypervisors, hardware); the customer secures security *in* the infrastructure (IAM, data encryption, network rules, application code, OS patching on IaaS).
- **Regions & Availability Zones (AZs):** A Region is a geographic area containing multiple physically isolated AZs (independent power/cooling/networking, low-latency links). Spread stateless compute and database replicas across \(\ge 2\) AZs for high availability; cross-region replication addresses regional disaster recovery.
- **VPC networking:**
  - **Public subnets** have a route to an **Internet Gateway (IGW)** and host only load balancers, API gateways, and NAT gateways.
  - **Private subnets** have no public IPs; databases, Spark workers, and internal services live here, accessing outbound internet via a **NAT Gateway** and reaching object storage/warehouses via **Private Endpoints** (AWS PrivateLink / GCP Private Service Connect / Azure Private Link) to avoid public internet traversal and NAT data-processing fees!
  - **Security Groups** (stateful instance-level firewalls) + **Network ACLs** + **DNS** + **TLS** enforce defense in depth.

## Implementation

Executable CPU **static validator** (no real cloud resources provisioned) verifying non-overlapping VPC public/private CIDR subnets and confirming databases reside only in private subnets without an IGW default route:

```python
import ipaddress

vpc = ipaddress.ip_network("10.0.0.0/16")
subnets = {
    "public-az1":  {"cidr": ipaddress.ip_network("10.0.1.0/24"), "route_0": "igw-1", "tier": "public"},
    "private-az1": {"cidr": ipaddress.ip_network("10.0.10.0/24"), "route_0": "nat-1", "tier": "private"},
    "private-az2": {"cidr": ipaddress.ip_network("10.0.11.0/24"), "route_0": "nat-1", "tier": "private"},
}

# Verify all subnets sit inside VPC and do not overlap
nets = [s["cidr"] for s in subnets.values()]
assert all(n.subnet_of(vpc) for n in nets)
for i in range(len(nets)):
    for j in range(i + 1, len(nets)):
        assert not nets[i].overlaps(nets[j])

# Policy check: database placement must be private and never route directly to IGW
db_subnet = subnets["private-az1"]
assert db_subnet["tier"] == "private" and not db_subnet["route_0"].startswith("igw-")
```

## Best practices, common mistakes and troubleshooting

- **Placing databases in public subnets with `0.0.0.0/0` ingress:** Exposes ports directly to internet scanners; always place databases in private subnets restricted to application security groups.
- **Routing high-volume S3/GCS data through NAT Gateways:** Incurs steep per-GB NAT processing charges; use free VPC Gateway Endpoints (S3/DynamoDB) or Private Endpoints.

## Validation

Validate CIDR allocations, route tables, and security-group ingress rules statically before any deployment.

## References

- [AWS Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) — latest accessed 2026-12-21.

## Related knowledge entries

- `cloud-architecture-review`
- `cloud-security-finops`
- `cloud-containers-kubernetes`
