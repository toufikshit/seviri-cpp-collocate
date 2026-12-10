# Changelog

## 0.6.0 (2026-12-10)
- `parallax_pipeline.process_crops`: parallax-correct CPP scenes held only as crops (e.g. CPP kept on Google Drive
  and cropped without a raw copy) with the CTX crops of the same nominal times. Parts go to their own results
  folder (`assemble` and `table` work on it unchanged); scenes already corrected in another results folder
  (`skip_results`) or twice in the crops are done once; scenes without a CTX crop wait for a later run; each crop
  file processed is logged in `crop_parallax_runs.csv`.
- Test: parts corrected from crops are identical to parts corrected from the raw TARs.

## 0.5.0 (2026-12-09)
- Adaptive crops (format `scc-crop-2`): besides the site windows, a crop keeps CML networks given as boxes
  (`cml_box`, `load_boxes`: link endpoints, period, pixel margin). A scene inside a network's period keeps every
  pixel of that network's links: each link's pixel bounding box plus the margin, overlapping rectangles merged
  (`box_rects`), so scattered links cost a few tight rectangles. Scenes outside every period keep the site windows
  only. Format-1 crops still read the same.
- `CropScene` reads pixels from site windows and box rectangles; `verify_crop_file` covers the box parts;
  `crop_manifest` lists the boxes per scene; `missing_boxes` finds crops made before a box was added.
- `crop_raw_tar(..., boxes=)`, `raw_deletion_plan(..., boxes=)` (a TAR whose crop lacks a needed box is kept).
- Test: points and CML results with the CTH parallax correction are identical from full files and from crops
  (real January 2022 scenes, 428 Zambia links, Italy box inactive).

## 0.4.0 (2026-12-09)
- New `crops` module: site-window crops of CM SAF level-2 scenes (CPP, CTX). One `*.crop.h5` per source TAR keeps,
  for every scene, a (2*half+1)^2-pixel window around every site for every full-disk variable (packed values and
  attributes unchanged), the scene's global attributes, time and scalar variables, the navigation once per grid,
  and the source member name, size and SHA-256. `crop_tar`, `verify_crop_file` (digest taken from the original
  file), `crop_manifest`, `crop_scene_paths`.
- `CropScene` reads a crop like a full scene (`<file>.crop.h5/<scene>` paths work in `extract`); `CropCTH` gives
  cloud-top height from CTX crops. The CTH parallax correction from crops equals the one from full files (test on
  real scenes, 172 sites, varying CTH; the search never leaves +-7 pixels, windows are +-20).
- `open_scene` opens either kind; the extraction engine and `run` use it.
- `parallax_pipeline`: `crop_raw_tar`, `crop_index`, `check_against_crops` (correction from crops vs stored parts,
  value by value), `raw_deletion_plan` (rules per CPP/CTX TAR) and `retire_tars` (removes a checked TAR and lists it
  in `<order>/retired.csv`; listing and order completeness count retired TARs as present, so they are never
  downloaded again). Raw TARs are no longer kept forever.
- Tests: crops vs full files; process -> crop -> check -> plan -> retire -> no re-download.

## 0.3.4 (2026-12-09)
- `plan_processing`: a held CPP TAR (order id not starting with ORD) no longer waits for days that no CTX order
  covers. A Drive TAR also holds days we never ordered CTX for; their scenes go to `missing_ctx.csv` and are
  processed if a CTX order for them is added later. CM SAF CPP orders still wait as before.
- Test: held TAR with one covered and one uncovered day.

## 0.3.3 (2026-12-09)
- Fix: `parallax_pipeline.assemble` used only the parts written by the newest package version. A part's
  configuration digest includes the version, so a run continued after an upgrade (0.3.1 -> 0.3.2 on MetaCentrum)
  wrote a new digest and the table held 5,888 of 16,608 scenes. Parts of every digest are now joined when they hold
  the same sites (the extraction code is unchanged since 0.2.2); a digest with other sites is left out and logged.
- `extraction.run.assemble_outputs` accepts a list of digests.
- CPP we already hold (e.g. copied from Google Drive) can be used instead of ordering it again:
  `add_held_tars(raw_dir, "HELD_...", tars)` reads each TAR in full and registers it as a verified local "order";
  with a row in the order file its scenes are paired with ordered CTX like any order. Order ids that do not start
  with ORD are never asked from CM SAF (`is_server_order`).
- Integration tests: a retry under another version still assembles both scenes; held CPP + ordered CTX is processed
  and the held order is not listed on the server.

## 0.3.2 (2026-12-09)
- Fix: CPP scenes were processed without CTX when the CTX order was still being transferred on the server. The
  server lists the order folder before its TARs are there; an empty folder counted as a complete order. Seen on
  MetaCentrum: 5,088 scenes of ORD74159 and 800 of ORD74046 were recorded as missing CTX. Now an order folder without
  TARs is not complete.
- Scenes recorded in `missing_ctx.csv` are processed when their CTX arrives later (same or next run) and listed in
  `resolved_ctx.csv`; the rest of the TAR is not processed again. A failed retry does not undo the TAR.
- Integration tests: empty CTX order folder waits; CTX arriving later is processed once.

## 0.3.1 (2026-12-08)
- `parallax_pipeline.run` reads the order file again whenever it changes, so orders added while a run is going are
  downloaded and processed by the same run. `keep_waiting=True` (with `wait_for_orders`) keeps the run waiting for such
  orders until `max_wait_hours`, instead of stopping when every known order is done. A new round then needs no
  restart and no new login.
- Integration test: an order pair appended to the file while a process-only run is going is processed.

## 0.3.0 (2026-12-08)
- New `parallax_pipeline`: CPP and CTX (cloud-top height) orders end to end with `parallax="cth"`. It downloads every
  ready TAR and keeps it (raw data are never deleted), pairs CPP and CTX scenes by nominal time, waits for the CTX
  order of a day before processing it, records scenes without CTX in `missing_ctx.csv`, overlaps downloads with
  processing and batches several TARs per extraction call so every CPU is busy. `assemble` and `table` give the
  corrected and uncorrected classes side by side.
- Members are unpacked and verified in parallel worker processes (48 on MetaCentrum: 200 scenes in 68 s, before 49
  scenes in 629 s). The workers call the importable `cmsaf.download.extract_members_from_tar`, so they also work when
  the module is loaded from a file. `wait_for_orders` re-lists the server until every order is ready; with
  `download=False` processing runs as its own job and follows another process's downloads.
- `table(points_nc, rows, keep_all=True)` keeps every site and 15-minute step and marks the rain steps in `in_rows`
  (default: only the rain steps).
- Integration test `tests/integration/test_parallax_pipeline.py` (genuine CPP scenes, synthetic CTX): pairing,
  waiting, missing-CTX record, shift about 10 km x tan(VZA) for a 10 km deck, uncorrected class equal to a plain
  native run, raw TARs kept, re-run does nothing.

## 0.2.2 (2026-11-30)
- Final outputs are never lost on a failed or interrupted write. `points.nc` / `cmls.nc` are written to a temporary
  file unique to the process, re-read in full and checked (time length = number of parts), and only then moved over
  the previous file.
- `extract(..., assemble=False)` / `run(..., assemble=False)` write per-scene parts only and leave the outputs
  untouched. This is for callers that process an order batch by batch: before, every batch overwrote the outputs with
  that batch's scenes alone until the final assembly.
- `extraction.run.concat_parts`: parts are read in parallel worker processes straight into numpy arrays and joined
  once per variable, with no `xr.concat`. Memory is about 1x the result instead of 2-3x. 1,500 parts were assembled
  3.8x faster (86 s vs 325 s), with the same result as `xr.concat`; it falls back to `xr.concat` if parts differ.
  `assemble_outputs` uses it (`workers=`, `log=`).

## 0.2.1 (2026-11-30)
- `mtg_li.dsd.run_station`: every station gets its own HOME under the given folder. disdrodb rewrites
  `~/.config_disdrodb.yml` on every run and reads it on import. With one shared HOME, stations run in parallel could
  read another station's half-written file and fail with `AttributeError: 'NoneType' object has no attribute 'items'`.
  Seen on MetaCentrum (ITALY/GID/TC-MI3) and reproduced: 1 of 180 parallel config rewrites failed with a shared HOME,
  0 of 180 with separate HOMEs.
- A station with products from an earlier attempt but no L2E 1MIN is reprocessed with `force=True`, because disdrodb
  refuses existing product folders otherwise. Raw data are kept.
- The log line for the metadata archive shows the git commit; it showed `?` before.

## 0.2.0 (2026-11-30)
- New `mtg_li` module: MTG Lightning Imager LI-2-LFL flashes from the EUMETSAT Data Store (MD5-verified, resumable,
  day-by-day) and per-minute flash features at point sites, merged with 1-min DISDRODB L2E. The features are counts
  within radii (confidence-filtered and all), nearest flash, radiance/footprint/groups/duration, ±1-min window counts,
  LI coverage and L1b warnings.
- Flashes without a `flash_filter_confidence` value are kept and counted separately. In 2024 this field is all fill;
  dropping those flashes would remove every 2024 flash.
- `mtg_li.dsd`: runs a pinned disdrodb (0.5.2) in its own venv and HOME: download → L0 → L1 → L2E 1MIN. It prunes raw
  files dated before a cut-off and makes the station metadata valid for the pinned version.
- New extra `[li]` (eumdac).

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
