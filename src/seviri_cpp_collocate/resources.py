"""CPUs and memory this process may actually use (laptops, PBS/MetaCentrum, SLURM, containers).

On a shared HPC node ``os.cpu_count()`` and the free memory describe the whole node, not the job. The usable share is
the minimum of every limit that is present:

* CPUs: the scheduler affinity mask (``os.sched_getaffinity``), the batch-system variables (``PBS_NCPUS``, ``NCPUS``,
  ``PBS_NUM_PPN``, ``SLURM_CPUS_PER_TASK``, ``SLURM_CPUS_ON_NODE``) and the cgroup CPU quota (v2 ``cpu.max``, v1
  ``cpu.cfs_quota_us / cpu.cfs_period_us``);
* memory: free memory (``psutil``) and the cgroup memory limit minus current usage (v2 ``memory.max`` and
  ``memory.current``, v1 ``memory.limit_in_bytes`` and ``memory.usage_in_bytes``).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

CPU_ENV = ("PBS_NCPUS", "NCPUS", "PBS_NUM_PPN", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE")


def _read(p: Path):
    try:
        return p.read_text().strip()
    except OSError:
        return None


def _cgroup_dirs(root: Path = Path("/sys/fs/cgroup"), proc: Path = Path("/proc/self/cgroup")):
    """Candidate cgroup directories of this process (v2 unified path first, then v1 controllers, then the root)."""
    dirs = []
    txt = _read(proc)
    if txt:
        for line in txt.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            ctrl, path = parts[1], parts[2].lstrip("/")
            if ctrl == "":
                dirs.append(root / path)
            for c in ctrl.split(","):
                if c in ("memory", "cpu", "cpuacct"):
                    dirs.append(root / c / path)
                    dirs.append(root / "cpu,cpuacct" / path)
    dirs += [root, root / "memory", root / "cpu", root / "cpu,cpuacct"]
    seen, out = set(), []
    for d in dirs:
        if d not in seen and d.exists():
            seen.add(d)
            out.append(d)
    return out


def cgroup_cpu_limit(root=Path("/sys/fs/cgroup"), proc=Path("/proc/self/cgroup")):
    best = None
    for d in _cgroup_dirs(root, proc):
        v2 = _read(d / "cpu.max")
        if v2:
            q, _, per = v2.partition(" ")
            if q != "max" and per:
                best = min(best or math.inf, int(q) / int(per))
        q1, p1 = _read(d / "cpu.cfs_quota_us"), _read(d / "cpu.cfs_period_us")
        if q1 and p1 and int(q1) > 0:
            best = min(best or math.inf, int(q1) / int(p1))
    return None if best is None else max(1, int(math.floor(best)))


def _reclaimable(d: Path) -> int:
    """Inactive page cache in the cgroup (freed by the kernel on demand; counted in memory.current)."""
    stat = _read(d / "memory.stat")
    if not stat:
        return 0
    vals = dict(l.split()[:2] for l in stat.splitlines() if len(l.split()) >= 2)
    for k in ("inactive_file", "total_inactive_file"):
        if k in vals:
            try:
                return int(vals[k])
            except ValueError:
                return 0
    return 0


def cgroup_memory_available(root=Path("/sys/fs/cgroup"), proc=Path("/proc/self/cgroup")):
    """limit - working set, where working set = usage - inactive file cache (as container runtimes compute it).

    Without the cache correction a job that has just downloaded or read many GB looks almost out of memory."""
    best = None
    for d in _cgroup_dirs(root, proc):
        lim = _read(d / "memory.max") or _read(d / "memory.limit_in_bytes")
        use = _read(d / "memory.current") or _read(d / "memory.usage_in_bytes")
        if lim and lim != "max" and int(lim) < 1 << 60:
            working = max(0, (int(use) if use else 0) - _reclaimable(d))
            free = int(lim) - working
            best = free if best is None else min(best, free)
    return best


def detect(root=Path("/sys/fs/cgroup"), proc=Path("/proc/self/cgroup"), environ=None) -> dict:
    """{'cpus', 'available_mb', 'sources'}: the usable CPUs and memory and which limits produced them."""
    env = os.environ if environ is None else environ
    cand = {"os.cpu_count": os.cpu_count() or 1}
    if hasattr(os, "sched_getaffinity"):
        try:
            cand["affinity"] = len(os.sched_getaffinity(0))
        except OSError:
            pass
    for k in CPU_ENV:
        try:
            v = int(str(env.get(k, "")).strip() or 0)
        except ValueError:
            v = 0
        if v > 0:
            cand[k] = v
    cg = cgroup_cpu_limit(root, proc)
    if cg:
        cand["cgroup_cpu"] = cg
    src_cpu = min(cand, key=cand.get)
    mem = {}
    try:
        import psutil
        mem["psutil_available"] = psutil.virtual_memory().available
    except Exception:  # noqa: BLE001
        pass
    cgm = cgroup_memory_available(root, proc)
    if cgm is not None:
        mem["cgroup_memory"] = cgm
    if mem:
        src_mem = min(mem, key=mem.get)
        avail_mb = mem[src_mem] / 2 ** 20
    else:
        src_mem, avail_mb = "default", 4096.0
    return dict(cpus=int(cand[src_cpu]), available_mb=float(max(avail_mb, 0.0)),
                sources=dict(cpus=src_cpu, memory=src_mem, cpu_candidates=cand,
                             memory_candidates_mb={k: round(v / 2 ** 20) for k, v in mem.items()}))
