"""
Runtime CPU, Memory, Cgroup (v1/v2), Swap, Pressure, and Disk Resource Discovery.

Designed for shared Linux production VMs (and unit-testable via custom paths):
- Inspects /proc/meminfo, /proc/cpuinfo, /proc/self/status, /proc/pressure/memory
- Inspects cgroup v2 (memory.max, memory.current, cpu.max) and cgroup v1 fallbacks
- Computes effective memory and CPU allocations without assuming full host RAM
- Evaluates memory pressure and dual-model activation safety
"""
from __future__ import annotations

import math
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


_CGROUP_V1_UNLIMITED_THRESHOLD = 1 << 60  # Kernel uses huge ~2^63 values for "max"


@dataclass(frozen=True)
class ResourceSnapshot:
    host_total_memory_bytes: Optional[int]
    host_available_memory_bytes: Optional[int]
    host_free_memory_bytes: Optional[int]
    swap_total_bytes: Optional[int]
    swap_free_bytes: Optional[int]
    swap_used_bytes: Optional[int]
    swap_used_ratio: Optional[float]
    cgroup_version: str
    cgroup_memory_limit_bytes: Optional[int]
    cgroup_memory_usage_bytes: Optional[int]
    effective_memory_limit_bytes: Optional[int]
    effective_available_memory_bytes: Optional[int]
    host_logical_cpus: int
    cgroup_cpu_quota_cores: Optional[float]
    effective_cpu_cores: float
    process_rss_bytes: Optional[int]
    psi_memory_some_avg10: Optional[float]
    psi_memory_full_avg10: Optional[float]
    disk_total_bytes: Optional[int]
    disk_free_bytes: Optional[int]
    memory_pressure_critical: bool
    pressure_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _read_text(path: Path) -> Optional[str]:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return None


def _parse_int_or_none(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    val = raw.strip().lower()
    if not val or val == "max":
        return None
    try:
        parsed = int(val)
        return parsed if parsed >= 0 else None
    except ValueError:
        return None


def _parse_meminfo(meminfo_path: Path) -> Dict[str, int]:
    text = _read_text(meminfo_path)
    if not text:
        return {}
    out: Dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*kB", line.strip())
        if m:
            out[m.group(1)] = int(m.group(2)) * 1024
    return out


def _parse_proc_status_rss(status_path: Path) -> Optional[int]:
    text = _read_text(status_path)
    if not text:
        return None
    for line in text.splitlines():
        m = re.match(r"^VmRSS:\s+(\d+)\s*kB", line.strip())
        if m:
            return int(m.group(1)) * 1024
    return None


def _parse_psi_memory(psi_path: Path) -> Dict[str, float]:
    text = _read_text(psi_path)
    if not text:
        return {}
    out: Dict[str, float] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        kind = parts[0]
        for item in parts[1:]:
            if item.startswith("avg10="):
                try:
                    out[kind] = float(item.split("=", 1)[1])
                except ValueError:
                    pass
    return out


def _parse_cpu_count(cpuinfo_path: Path) -> int:
    text = _read_text(cpuinfo_path)
    if text:
        processors = [l for l in text.splitlines() if l.strip().startswith("processor")]
        if processors:
            return len(processors)
    return max(1, os.cpu_count() or 1)


def collect_resource_snapshot(
    model_storage_path: str | Path = ".",
    proc_root: str | Path = "/proc",
    cgroup_root: str | Path = "/sys/fs/cgroup",
    min_available_memory_mb: int = 2048,
    swap_critical_ratio: float = 0.95,
    psi_critical_avg10: float = 25.0,
) -> ResourceSnapshot:
    proc = Path(proc_root)
    cg = Path(cgroup_root)

    meminfo = _parse_meminfo(proc / "meminfo")
    host_total = meminfo.get("MemTotal")
    host_avail = meminfo.get("MemAvailable")
    host_free = meminfo.get("MemFree")
    swap_total = meminfo.get("SwapTotal")
    swap_free = meminfo.get("SwapFree")
    swap_used = (swap_total - swap_free) if (swap_total is not None and swap_free is not None) else None
    swap_ratio = (
        round(swap_used / swap_total, 4)
        if (swap_total is not None and swap_total > 0 and swap_used is not None)
        else None
    )

    rss_bytes = _parse_proc_status_rss(proc / "self" / "status")
    psi = _parse_psi_memory(proc / "pressure" / "memory")
    psi_some = psi.get("some")
    psi_full = psi.get("full")

    logical_cpus = _parse_cpu_count(proc / "cpuinfo")

    # Cgroup v2 first, then v1 fallback
    cg_version = "none"
    cg_mem_limit: Optional[int] = None
    cg_mem_usage: Optional[int] = None
    cg_cpu_cores: Optional[float] = None

    v2_mem_max = cg / "memory.max"
    v2_mem_cur = cg / "memory.current"
    v2_cpu_max = cg / "cpu.max"
    v1_mem_lim = cg / "memory" / "memory.limit_in_bytes"
    v1_mem_use = cg / "memory" / "memory.usage_in_bytes"
    v1_cpu_quota = cg / "cpu" / "cpu.cfs_quota_us"
    v1_cpu_period = cg / "cpu" / "cpu.cfs_period_us"

    if v2_mem_max.is_file() or v2_mem_cur.is_file() or v2_cpu_max.is_file():
        cg_version = "v2"
        cg_mem_limit = _parse_int_or_none(_read_text(v2_mem_max))
        cg_mem_usage = _parse_int_or_none(_read_text(v2_mem_cur))
        cpu_raw = _read_text(v2_cpu_max)
        if cpu_raw:
            parts = cpu_raw.strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q = _parse_int_or_none(parts[0])
                p = _parse_int_or_none(parts[1])
                if q and p and p > 0:
                    cg_cpu_cores = round(q / p, 3)
    elif v1_mem_lim.is_file() or v1_mem_use.is_file() or v1_cpu_quota.is_file():
        cg_version = "v1"
        raw_lim = _parse_int_or_none(_read_text(v1_mem_lim))
        if raw_lim is not None and raw_lim < _CGROUP_V1_UNLIMITED_THRESHOLD:
            cg_mem_limit = raw_lim
        cg_mem_usage = _parse_int_or_none(_read_text(v1_mem_use))
        q = _parse_int_or_none(_read_text(v1_cpu_quota))
        p = _parse_int_or_none(_read_text(v1_cpu_period))
        if q is not None and q > 0 and p is not None and p > 0:
            cg_cpu_cores = round(q / p, 3)

    # Effective memory bounds
    effective_limit = host_total
    if cg_mem_limit is not None:
        effective_limit = min(host_total, cg_mem_limit) if host_total is not None else cg_mem_limit

    cg_remaining = (
        max(0, cg_mem_limit - cg_mem_usage)
        if (cg_mem_limit is not None and cg_mem_usage is not None)
        else None
    )
    effective_avail = host_avail
    if cg_remaining is not None:
        effective_avail = min(host_avail, cg_remaining) if host_avail is not None else cg_remaining

    effective_cpus = float(logical_cpus)
    if cg_cpu_cores is not None and cg_cpu_cores > 0:
        effective_cpus = min(float(logical_cpus), cg_cpu_cores)

    # Disk space check
    disk_total: Optional[int] = None
    disk_free: Optional[int] = None
    try:
        probe = Path(model_storage_path)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        du = shutil.disk_usage(probe)
        disk_total = du.total
        disk_free = du.free
    except OSError:
        pass

    # Memory pressure assessment
    pressure_reasons = []
    if effective_avail is not None and effective_avail < (min_available_memory_mb * 1024 * 1024):
        pressure_reasons.append(
            f"effective_available_mb={round(effective_avail / (1024 ** 2), 1)} < {min_available_memory_mb}"
        )
    if psi_full is not None and psi_full >= psi_critical_avg10:
        pressure_reasons.append(f"psi_full_avg10={psi_full} >= {psi_critical_avg10}")
    if swap_ratio is not None and swap_ratio >= swap_critical_ratio and (
        effective_avail is not None and effective_avail < (min_available_memory_mb * 2 * 1024 * 1024)
    ):
        pressure_reasons.append(f"swap_used_ratio={swap_ratio} >= {swap_critical_ratio}")

    return ResourceSnapshot(
        host_total_memory_bytes=host_total,
        host_available_memory_bytes=host_avail,
        host_free_memory_bytes=host_free,
        swap_total_bytes=swap_total,
        swap_free_bytes=swap_free,
        swap_used_bytes=swap_used,
        swap_used_ratio=swap_ratio,
        cgroup_version=cg_version,
        cgroup_memory_limit_bytes=cg_mem_limit,
        cgroup_memory_usage_bytes=cg_mem_usage,
        effective_memory_limit_bytes=effective_limit,
        effective_available_memory_bytes=effective_avail,
        host_logical_cpus=logical_cpus,
        cgroup_cpu_quota_cores=cg_cpu_cores,
        effective_cpu_cores=effective_cpus,
        process_rss_bytes=rss_bytes,
        psi_memory_some_avg10=psi_some,
        psi_memory_full_avg10=psi_full,
        disk_total_bytes=disk_total,
        disk_free_bytes=disk_free,
        memory_pressure_critical=bool(pressure_reasons),
        pressure_reason="; ".join(pressure_reasons) if pressure_reasons else "ok",
    )


def clamp_inference_threads(
    requested_threads: int,
    max_configurable_threads: int,
    snapshot: ResourceSnapshot,
) -> int:
    """Never allocate more CPU threads than effective CPU allocation or configured cap."""
    cpu_cap = max(1, int(math.floor(snapshot.effective_cpu_cores)))
    return max(1, min(requested_threads, max_configurable_threads, cpu_cap))


def can_activate_dual_models(
    candidate_size_bytes: int,
    snapshot: ResourceSnapshot,
    allow_dual_activation: bool,
    safety_reserve_bytes: int = 8 * 1024 * 1024 * 1024,
) -> bool:
    """
    Determine whether a second full model instance can safely load in RAM alongside
    the active model without risking OOM on shared workloads.
    """
    if not allow_dual_activation:
        return False
    if snapshot.memory_pressure_critical:
        return False
    if snapshot.effective_available_memory_bytes is None:
        return False
    # Need room for candidate model + active model overhead + safety reserve
    required = int(candidate_size_bytes * 1.35) + safety_reserve_bytes
    return snapshot.effective_available_memory_bytes >= required
