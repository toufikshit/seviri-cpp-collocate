# Changelog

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
