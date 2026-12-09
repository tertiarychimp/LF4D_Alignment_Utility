"""Resource discovery and conservative worker allocation for LF4D fusion."""
from __future__ import annotations

import os
from pathlib import Path


def _positive_int(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
        return None if value == "max" else int(value)
    except (OSError, ValueError):
        return None


def effective_cpu_count() -> int:
    """Return the container CPU quota when Docker provides one."""
    v2 = Path("/sys/fs/cgroup/cpu.max")
    try:
        quota, period = v2.read_text(encoding="utf-8").split()
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    quota = _positive_int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"))
    period = _positive_int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"))
    if quota and period and quota > 0:
        return max(1, quota // period)
    return os.cpu_count() or 1


def available_memory_bytes() -> int:
    """Use cgroup headroom when limited, otherwise host available physical RAM."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    host_available = int(os.sysconf("SC_AVPHYS_PAGES")) * page_size
    for limit_path, usage_path in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        limit, usage = _positive_int(limit_path), _positive_int(usage_path)
        # Docker's unlimited v1 sentinel must not be considered a real cap.
        if limit and usage is not None and limit < (1 << 60):
            return max(0, min(host_available, limit - usage))
    return host_available


def choose_worker_allocation(group_count: int, estimated_worker_bytes: int, requested_workers: int | None = None) -> dict:
    """Allocate at most 80% CPU and 75% available memory to column workers."""
    if group_count < 1:
        raise ValueError("At least one Z-column is required.")
    if requested_workers is not None and requested_workers < 1:
        raise ValueError("workers must be positive")
    logical_cpus = effective_cpu_count()
    available_memory = available_memory_bytes()
    cpu_budget = max(1, int(logical_cpus * 0.80))
    memory_budget = int(available_memory * 0.75)
    # Never allow a zero estimate to create unlimited process concurrency.
    memory_limited_workers = max(1, memory_budget // max(estimated_worker_bytes, 1))
    automatic = min(group_count, cpu_budget, memory_limited_workers)
    # An explicit request can lower concurrency but never bypass the safe budget.
    workers = min(automatic, requested_workers) if requested_workers is not None else automatic
    threads = max(1, cpu_budget // workers)
    return {
        "logical_cpus": logical_cpus,
        "available_memory_bytes": available_memory,
        "cpu_budget": cpu_budget,
        "memory_budget_bytes": memory_budget,
        "estimated_worker_bytes": estimated_worker_bytes,
        "memory_limited_workers": memory_limited_workers,
        "worker_count": workers,
        "threads_per_worker": threads,
        "requested_workers": requested_workers,
    }
