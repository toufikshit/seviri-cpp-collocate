from pathlib import Path

from seviri_cpp_collocate.extraction.run import auto_workers
from seviri_cpp_collocate.resources import cgroup_cpu_limit, cgroup_memory_available, detect


def _cg_v2(tmp_path, cpu_max="400000 100000", mem_max=str(8 << 30), mem_cur=str(2 << 30)):
    root = tmp_path / "cg"
    d = root / "pbs.service" / "job42"
    d.mkdir(parents=True)
    (d / "cpu.max").write_text(cpu_max)
    (d / "memory.max").write_text(mem_max)
    (d / "memory.current").write_text(mem_cur)
    proc = tmp_path / "cgroup"
    proc.write_text("0::/pbs.service/job42\n")
    return root, proc


def test_cgroup_v2_limits(tmp_path):
    root, proc = _cg_v2(tmp_path)
    assert cgroup_cpu_limit(root, proc) == 4
    assert cgroup_memory_available(root, proc) == 6 << 30
    r = detect(root, proc, environ={})
    assert r["cpus"] <= 4
    assert r["available_mb"] <= 6 * 1024 + 1


def test_cgroup_v1_and_unlimited(tmp_path):
    root = tmp_path / "cg"
    for c in ("memory", "cpu"):
        (root / c / "job7").mkdir(parents=True)
    (root / "memory/job7/memory.limit_in_bytes").write_text(str(16 << 30))
    (root / "memory/job7/memory.usage_in_bytes").write_text(str(1 << 30))
    (root / "cpu/job7/cpu.cfs_quota_us").write_text("-1")
    (root / "cpu/job7/cpu.cfs_period_us").write_text("100000")
    proc = tmp_path / "cgroup"
    proc.write_text("5:memory:/job7\n4:cpu,cpuacct:/job7\n")
    assert cgroup_memory_available(root, proc) == 15 << 30
    assert cgroup_cpu_limit(root, proc) is None  # -1 = no quota


def test_batch_environment_limits_cpus(tmp_path):
    r = detect(tmp_path / "none", tmp_path / "none", environ={"PBS_NCPUS": "3"})
    assert r["cpus"] <= 3
    r = detect(tmp_path / "none", tmp_path / "none", environ={"NCPUS": "bad", "SLURM_CPUS_PER_TASK": "2"})
    assert r["cpus"] <= 2


def test_auto_workers_reports_sources():
    w = auto_workers(100)
    assert w["workers"] >= 1 and w["cpu_source"] and w["memory_source"]
    assert auto_workers(3, requested=8)["workers"] == 3
    _ = Path
