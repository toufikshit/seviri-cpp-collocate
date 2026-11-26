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


def test_page_cache_counts_as_available(tmp_path):
    # 8 GiB limit, 7.9 GiB "used" of which 7 GiB is inactive file cache (just downloaded TARs) -> ~7.1 GiB available
    root, proc = _cg_v2(tmp_path, mem_max=str(8 << 30), mem_cur=str(int(7.9 * 2**30)))
    d = root / "pbs.service" / "job42"
    (d / "memory.stat").write_text(f"anon {int(0.9 * 2**30)}\ninactive_file {7 << 30}\nactive_file 0\n")
    avail = cgroup_memory_available(root, proc)
    assert abs(avail / 2**30 - 7.1) < 0.01


def test_concurrent_hdf5_verification_of_tar_windows(tmp_path):
    """Several threads verifying members read through file-like TAR windows (as parallel downloads do)."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor
    from seviri_cpp_collocate.cmsaf.integrity import verify_hdf5_chunks
    from seviri_cpp_collocate.cmsaf.sources import local_source
    from seviri_cpp_collocate.cmsaf.tar_index import walk_tar
    from tests.conftest import write_scene
    names = []
    for i in range(4):
        names.append(write_scene(tmp_path / f"CPPin2022011212{i:02d}00405SVMSGI1MD.nc", time=f"2022-01-12T12:{i:02d}:00"))
    t = tmp_path / "x.tar"
    with tarfile.open(t, "w") as tf:
        for n in names:
            tf.add(n, arcname=n.name)
    members = list(walk_tar(local_source(t)))

    def one(m):
        return verify_hdf5_chunks(local_source(t).window(m.data_offset, m.size))["n_chunks"]
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(one, members * 3))
    assert out == [32] * 12
