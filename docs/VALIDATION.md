# Validation report (v0.1.0, 2026-11-26)

All numbers below come from runs of this version. The material falls into three groups:
- **Synthetic scenes:** the unit tests (`tests/unit`). They run in CI.
- **Genuine CM SAF data:** ORD73004, CLAAS-3 ICDR CPP, Meteosat-11 (MSG4), 2022-01-12 to 2022-01-20; the order has
  864 scenes. The integration tests (`tests/integration`) run where these files are present.
- **Independent references:** an earlier, separately written navigation implementation; the CM SAF auxiliary file;
  PROJ; Satpy; and an independent CML–CPP extraction (`seviri_cml` v0.13).

Scope of the genuine data used: 10 scenes plus one whole TAR (`ORD73004_14.tar`, 19 scenes). CM SAF data are not
redistributed here.

## 1. Data access (ORD73004, live server)

| check | result |
|---|---|
| authentication | HTTP 200 for the order directory (netrc credentials; never printed or stored) |
| inventory | 14 TARs, 55,522,856,960 B (51.71 GiB); 864 members = 864 scenes, 2022-01-12 00:00 to 2022-01-20 23:45; 15 min cadence; 0 missing slots; 0 duplicates; product CPP only |
| range support | every TAR answers `Range: bytes=0-0` with 206 and `Content-Range`; multi-range answers 206 `multipart/byteranges`; out-of-range answers 416 |
| official checksums | none on the server (404 for `*.md5`, `MD5SUMS`, `md5sum.txt`) |
| TAR header walk | all 864 member headers checksum-verified with 512 B range reads (16.8 s for the whole order) |
| selective retrieval | 10 members fetched by byte range; each verified: size equal to the TAR header, header re-read, 98/98 compressed chunks inflated with valid Adler-32; SHA-256 recorded |
| whole-TAR path | `ORD73004_14.tar` (335,974,400 B) fetched in parallel resumable segments; size equals the server's; MD5 `e356129b9d00c0903584eecf53b8c20b` recorded (no official value exists); all 19 members' 1,862 chunks verified |
| range bytes vs conventional extraction | the range-retrieved member `CPPin20220120234500…` is SHA-256-identical to `tarfile` extraction from the whole TAR |
| remote streaming | 200 pixels read over HTTP ranges straight out of the remote TAR (prefix inflation) equal the local file for `cph_ext` and `cot` |
| throughput | 3.8 MB/s on one connection and about 6 MB/s with 6 connections in the morning; later the same day the server delivered under 0.3 MB/s (server-side) |

## 2. Variable audit (genuine V004/ICDR files)

**Metadata.**
- Title: "ICDR of CM SAF CLoud property dAtAset using SEVIRI (CLAAS), edition 3".
- `id`: DOI:10.5676/EUM_SAF_CM/CLAAS/V003; `product_version` 3.0; `CMSAF_L2_processor` CPP v6.0; platform Meteosat-11
  (`platform_flag` 4).
- `record_status` 0; `georef_offset_corrected` 1.
- Actual satellite position: `subsatellite_lon` −0.451°, `subsatellite_lat` −0.160°, `subsatellite_alt` 35,788,698 m.
- Projection: geostationary, sweep y, a = 6,378,169 m, b = 6,356,583.8 m, h = 35,785,831 m, λ0 = 0.
- Axes: x and y each have 3712 points spaced 8.384333e−5 rad; x increases eastward and y decreases with row.
- `time` = 19004.5 days since 1970-01-01 = 2022-01-12 12:00, equal to `time_coverage_start`; `time_coverage_end` is
  12:15.

**Gridded variables** (int16 (1, 3712, 3712), gzip, chunks 1856 × 1856, `_FillValue` −1 unless stated):

| variable | units | scale_factor | add_offset | valid_range | notes |
|---|---|---|---|---|---|
| `cph_ext` | 1 | 1 | 0 | [0, 9] | `flag_values` 0…9: clear, not_used, not_used, water, supercooled, not_used, opaque_ice, cirrus, overlap, overshooting_convection |
| `cph` | 1 | 1 | 0 | [0, 2] | `flag_values` 0, 1, 2: clear, liquid, ice |
| `cot`, `cot_unc` | 1 | 0.01 | 0 | [0, 32767] | |
| `cwp`, `cwp_unc` | kg/m2 | 0.0002 | 0 | [0, 32767] | |
| `cre`, `cre_unc` | m | 1e−8 | 0 | [0, 32767] | |
| `cdnc`, `cdnc_unc` | m−3 | 1e5 | 0 | [0, 32767] | |
| `cgt`, `cgt_unc` | m | 1 | 0 | [0, 32767] | |
| `h_sigma` | 1 | 1e−4 | 0 | [0, 32767] | |
| `processing_flag` (uint16) | – | – | – | – | bit field (13 `flag_meanings`), `_FillValue` 0 |
| `*_16` variants | | | | | 1.6 µm retrievals |

**`cph_ext` checks** (all 10 scenes, every pixel):
- the code table equals the documented one on every scene;
- only codes {−1, 0, 3, 4, 6, 7, 8, 9} occur;
- the nesting in `cph` is exact: 3 and 4 → liquid; 6, 7, 8 and 9 → ice; 0 → clear; −1 ↔ −1.

On 2022-01-12 12:00 the counts were: clear 4,897,699; water 1,986,727; supercooled 942,937; opaque ice 580,167;
cirrus 1,495,518; overlap 242,586; overshooting convection 68,051.

**Decoding.** Decoded values equal independent `netCDF4` reads (mask, scale and offset) for every gridded variable at
3000 random pixels. Fill and out-of-range values never become valid (unit tests).

**CTH.** The CPP files contain no cloud-top height. No CM SAF cloud-top (CTX) files were found locally or on the user's
Drive for this period. **The `cth` parallax mode could therefore not be run on genuine CTH** (see section 9).

## 3. Geolocation

| test | result |
|---|---|
| forward vs PROJ `geos` (20,000 random points) | max difference 1.1e−16 rad; visibility masks identical |
| round trip (pixel centre → lat/lon → pixel) | 0 mismatches |
| vs CM SAF aux lat/lon (`claas3_level2_aux_data.nc`, g = 1), random pixels | max 1.6e−6 m, median 1e−9 m; off-disk masks 100 % identical |
| 125 DISDRODB station pixels vs the independent navigation implementation (A/B/D audit, g = 1) | 0 / 125 mismatches; station-to-centre distance identical to 1.2e−7 km |
| orientation | row 0 north, column 0 west; pixel (1856, 1856) centre = sub-satellite point (aux lat/lon = 0) |
| other sub-satellite longitude (41.5° E, synthetic) | matches PROJ to 1e−12 rad, i.e. the grid is not hard-coded |
| edges | off-disk and outside-grid targets get −1/invalid and are never clipped to an edge pixel |

## 4. Scan time

| test | result |
|---|---|
| shipped per-row table vs aux `acq_time` (300 random rows) | equal within 1e−3 s |
| aux structure | constant along each row (within-row std 0); identical for g = 0/1; about 0.6 s steps every 3 rows (3-line swaths); 26.8 s (south edge) → 388.3 s (equator) → 749.9 s (north edge) |
| 125 station scan offsets vs the independent implementation | max difference 6e−5 s |
| real outputs, 125 sites × 10 scenes | offsets 635.6–725.9 s (12 min after nominal for Europe); `interval_start` equals the nominal slot for 100 % of the site-times, i.e. no one-slot shift |
| interval assignment | floor onto the user grid: 12:14:59.999 → 12:00, 12:15:00 → 12:15; `start`, `end` and `centre` labels (unit tests) |
| Zambia CML paths | scan-time spread along any path ≤ 4.2 s |
| nominal-time mismatch (`time` ≠ `time_coverage_start`) | raises (unit test) |
| independent time-label check | the independent `seviri_cml` Zambia extraction matches ours at the **same** nominal label (`cph` mode 100 % agreement; COT r = 0.99999). Against the ±15 min labels, `cph` agreement drops to 96.9 % / 95.1 % and COT r to 0.83 / 0.91 |

## 5. Parallax

| test | result |
|---|---|
| CTH = 0 | displacement 0; 1 m cloud < 0.01 km; CTH = 0 everywhere → selected pixel = native for all targets |
| direction and response | apparent position poleward (away from the sub-satellite point) in both hemispheres; grows with height and with VZA; within 10 % of H·tan(VZA) |
| vs the independent audit's apparent pixels (125 stations × H = 2…14 km, nominal satellite) | **0 pixel mismatches**; displacement difference ≤ 0.4 m |
| vs Satpy `get_parallax_corrected_lonlats` (spherical Earth) | round-trip residual ≤ 0.39 km at H = 10 km and ≤ 1.1 % of the displacement for VZA < 75°; up to 2.4 km at the limb |
| actual vs nominal satellite position (MSG4 at −0.45°) | up to 0.61 km change for a 10 km cloud at the 125 stations, so the actual position is used |
| height-profile interpolation vs direct computation | < 0.001 pixel |
| synthetic cloud inversion (fig. F3): cylindrical cloud of 8 km radius with 10 km tops over 50° N 10° E, rendered with the forward model only | all 8 targets under the cloud are assigned class 9 with status `corrected` (6 of them have a **clear** native pixel); corrected cloud location 0.6–3.3 km from the target, within the half-diagonal of a 3.9 × 5.6 km pixel; native→selected shift 12–19 km. A target in the apparent "shadow" (native pixel cloudy, nothing above it) is flagged `unresolved`. A far clear target gets `clear`. |
| CTH perturbation | `parallax_stable` reports whether ±1 km changes the pixel; a 6 km height change moves the pixel at 50° N (unit test) |
| no silent correction | `parallax='cth'` without a CTH source raises `MissingCTHError`. A scene without a matching CTH file is recorded as **FAILED** and is not processed natively. |
| real displacement at the 125 DISDRODB sites (MSG4 2022-01-12, fig. F4) | median 2.8 / 8.5 / 14.2 / 19.9 km for H = 2 / 6 / 10 / 14 km (max 6.6 / 19.8 / 33.2 / 46.6 km); the pixel changes at 42 % of the sites for H = 2 km and at all sites for H ≥ 4 km |
| real class sensitivity (fig. F5; `sensitivity` mode, 125 sites × 10 genuine scenes, 1250 site-times) | `cph_ext` differs from the native pixel in 2.1 / 6.6 / 10.2 / 14.9 / 20.3 % of site-times for 1 / 2 / 6 / 10 / 14 km; when the native pixel is cloudy, in 5.4 / 8.0 / 17.8 / 27.9 / 38.8 % |

## 6. Integrity and decoding (unit tests on synthetic NetCDF4 + TAR)

- TAR header walk offsets give bytes identical to `tarfile` extraction, including GNU long names.
- A corrupted header fails its checksum; a truncated archive is detected.
- A single flipped byte inside a compressed chunk fails the member verification; a wrong size fails.
- Fill values and out-of-range values never become valid; `scale_factor` and `add_offset` are decoded correctly;
  categorical codes are returned unchanged.
- A `cph_ext` code table that differs from the documented one raises. A file without `cph_ext` raises
  `MissingVariableError` naming the product; `cph` is never substituted.

## 7. CML geometry and aggregation (unit tests + genuine Zambia network)

| test | result |
|---|---|
| geodesic sampling | samples on one WGS84 geodesic; equal spacing (rtol 1e−6); the first sample is half a segment from the endpoint; weights sum to 1; the midpoint is at L/2 |
| endpoint checks | invalid coordinates and duplicates raise; identical endpoints, > 100 km and a stated-vs-geodesic length mismatch are flagged |
| categorical aggregation (two-class synthetic field, link centred on the class boundary) | fractions 0.5 ± 0.03 each; covered fraction 1; dominant class is a genuine code; codes never averaged |
| continuous weights | the length-weighted COT mean equals the profile-weighted mean (rtol 1e−5) |
| sampling refinement (20 random links) | class fractions differ by ≤ 0.03 between 20 and 80 samples per pixel spacing, and by ≤ 0.11 between 5 and 80 |
| short link (150 m) | 1 pixel |
| independent extraction (`seviri_cml` v0.13, 428 Zambia links, 2022-01-12 12:00) | basic `cph` path mode agrees for **428 / 428** links; COT r = 0.99999, median absolute difference 0.005 |
| genuine Zambia network, 10 scenes (4,280 link-scenes) | covered fraction median 1.0; 1–6 classes per path (74 % one class, 19 % two); dominant share < 0.5 for 2.2 %; 3 pixels per path median (max 29); the midpoint pixel equals the dominant class for 96.0 % of the link-scenes |

## 8. Reproducibility

- Identical inputs give byte-for-byte identical arrays, whether run with 1 worker or with 2.
- Resuming after an interrupted run (2 of 3 scenes done) gives the same output as a fresh run. Parts made with
  another configuration are not reused (configuration digest).
- Each time step stores `source_file`, `product_version`, `product_id` (DOI), `platform`, `grid_signature`, the
  satellite position used, and the software version and configuration. Retrieval manifests store SHA-256 / MD5.

## 9. Benchmark

Hardware: Windows 11, 14 logical CPUs, 15.5 GB RAM. The machine was shared with other sessions throughout: several
cores were busy and only 3–5 GB of memory was available. Measured numbers are in `BENCHMARK` below.

Workers are sized automatically as min(CPUs, 0.7 × available memory / estimated per-worker memory), capped by the
number of scenes. The real 10-scene run with 125 sites and 428 CMLs used 9 workers: 10.8 s of extraction plus 2.1 s of
assembly.

The benchmark used 40 scene files: the 10 genuine scenes, each hard-linked four times under distinct names.

| case | targets (samples) | workers | extraction s | total s incl. assembly | scenes/s | target·scenes/s | peak RSS all processes |
|---|---|---|---|---|---|---|---|
| real: 125 sites + 428 CMLs | 553 (36,037) | 1 | 23.7 | 24.1 | 1.69 | 935 | 186 MB |
| same | 553 | 4 | 9.6 | 10.0 | 4.18 | 2,311 | 837 MB |
| same | 553 | 8 | 10.3 | 10.8 | 3.88 | 2,143 | 1,446 MB |
| same, `workers="auto"` (→ 9) | 553 | 9 | 10.5 | 10.9 | 3.82 | 2,115 | 1,589 MB |
| synthetic: 5000 points + 2000 CMLs over the disk, auto (→ 7) | 7,000 (104,077) | 7 | 14.7 | 15.5 | 2.73 | 19,074 | 1,582 MB |
| real, `parallax="sensitivity"`, auto (→ 5) | 553 | 5 | 14.6 | 15.1 | 2.74 | 1,516 | 1,139 MB |

Process-pool start-up on Windows (spawn) is included and is amortised over longer runs. Beyond about 4 workers the
shared machine (disk and other loads) limited the speed-up. At the measured 4 scenes/s, the full 864-scene order would
take about 4 minutes once the scenes are local.

The extraction cost per scene is dominated by inflating the gzip chunks that contain targets. It is independent of the
number of targets in those chunks: 5000 points plus 2000 CMLs over the whole disk cost about the same per scene as
553 targets.

## 10. Limitations

1. **The parallax correction is validated geometrically, not on genuine CTH.** The checks that were done:
   - zero-CTH, direction and VZA behaviour;
   - an exact match to an independent implementation;
   - Satpy agreement;
   - a synthetic forward-rendered cloud.

   ORD73004 has no CTH, and no CM SAF CTX files for 2022-01-12…20 were available. Running `parallax='cth'` on real
   data needs the matching CLAAS-3 CTX order. The reader assumes variable `cth` with a `units` attribute of m or km
   and the same grid; this has **not yet been checked on a genuine CTX file**.
2. **CTH reference:** heights are treated as above the ellipsoid (≈ MSL; geoid ignored) unless
   `cth_reference='ground'`. Confirm the convention from the CTX product documentation before use.
3. Only the 3712 × 3712 full-disk grid has a scan-time table. Other grids (rapid scan, HRV) are navigated but stop at
   the scan-time step.
4. Only the CLAAS-3 `cph_ext` code table is accepted. Any other table stops with an error by design.
5. The full ORD73004 period was not processed in this validation. That needs the 51.7 GiB transfer (user approval
   pending), and the server slowed to under 0.3 MB/s on 2026-11-26.
6. Remote pixel streaming (HTTP prefix reads) is validated at scene level, but `extract()` currently works on local
   files.
