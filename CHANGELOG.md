# Changelog

## 0.1.3 (2026-11-26)
- CML profiles are written as gzip CSV when no parquet engine is installed, instead of failing every scene
  (seen on a JupyterHub kernel without pyarrow).

## 0.1.2 (2026-11-26)
- HDF5 verification is serialised across threads (h5py fails with "no VOL object wrap context" when several threads
  read file-like TAR windows at once); parallel downloads are unaffected.
- Container/cgroup memory: inactive page cache counts as available (a job that had just downloaded data looked out of memory).

## 0.1.1 (2026-11-26)
- Worker sizing uses the CPUs and memory the job may actually use (affinity mask, PBS/SLURM variables, cgroup v1/v2
  limits), not the whole node; important on MetaCentrum and other shared HPC nodes.
- Order listing and size probes retry when the server drops a connection.

## 0.1.0 (2026-11-26)
First release.
- `download`: CM SAF order inventory (TAR headers over HTTP ranges), selective member retrieval with resume and
  chunk-level integrity checks, whole-TAR fallback with MD5 recording, 5 GiB safety limit.
- `extract`: points and CML paths, scene-parallel worker pool, one read per scene, incremental parts and resume;
  `cph_ext` kept as genuine codes (class fractions along paths, never averaged); scan-time per pixel row;
  parallax modes `none`, `cth` (exact line-of-sight inversion with CTH), `sensitivity`.
- `plot`, `inspect`, `validate`; CLI `cmsaf-cpp`.
