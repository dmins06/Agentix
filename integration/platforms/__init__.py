"""Platform capability contracts and local environment probes."""

from .antigravity import AntigravityAdapter
from .base import (
    CAPABILITY_KEYS,
    CAPABILITY_STATUSES,
    PLATFORM_DESCRIPTORS,
    CompatibilityDescriptor,
    PlatformAdapter,
    get_platform_descriptor,
    list_platform_descriptors,
    make_capability,
    probe_executables,
    probe_mcp_sdk,
)

__all__ = [
    "AntigravityAdapter",
    "CAPABILITY_KEYS",
    "CAPABILITY_STATUSES",
    "CompatibilityDescriptor",
    "PLATFORM_DESCRIPTORS",
    "PlatformAdapter",
    "get_platform_descriptor",
    "list_platform_descriptors",
    "make_capability",
    "probe_executables",
    "probe_mcp_sdk",
]
