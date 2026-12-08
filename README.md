# seviri-cpp-collocate

`seviri-cpp-collocate` extracts **CM SAF SEVIRI cloud physical properties** (CPP, CLAAS-3), including the **extended
cloud phase `cph_ext`**. It works at **point sites** (disdrometers, gauges, stations) and along **commercial microwave
links** (CMLs). It uses exact native MSG geolocation and per-pixel scan time, and offers a cloud-top-height
**parallax correction**.

Three functions cover the workflow:

```python
import seviri_cpp_collocate as scc

if __name__ == "__main__":   # extraction uses a process pool (required on Windows)
    scc.download("ORD73004", "cmsaf", start="2022-01-12T12:00", end="2022-01-12T12:45")   # order id + credentials
    scc.extract("cmsaf/scenes", "out", points="sites.csv", cmls="links.csv")              # -> out/points.nc, out/cmls.nc
    scc.plot("out/points.nc", scene="cmsaf/scenes/CPPin20220112120000405SVMSGI1MD.nc", out="map.png")
```

The same steps from the command line:

```bash
cmsaf-cpp download ORD73004 cmsaf --start 2022-01-12T12:00 --end 2022-01-12T12:45
cmsaf-cpp extract cmsaf/scenes out --points sites.csv --cmls links.csv --parallax sensitivity --neighbourhood
cmsaf-cpp plot out/points.nc map.png --scene cmsaf/scenes/CPPin20220112120000405SVMSGI1MD.nc
cmsaf-cpp inspect cmsaf/scenes/CPPin20220112120000405SVMSGI1MD.nc      # variable / class-code audit
cmsaf-cpp validate cmsaf/scenes/CPPin20220112120000405SVMSGI1MD.nc --aux claas3_level2_aux_data.nc
cmsaf-cpp download ORD73004 cmsaf --inventory-only                       # list TARs and scenes only
```

## Install

```bash
pip install "git+https://github.com/toufikshit/seviri-cpp-collocate"
pip install "seviri-cpp-collocate[plot,parquet] @ git+https://github.com/toufikshit/seviri-cpp-collocate"
pip install "seviri-cpp-collocate[satpy] @ git+https://github.com/toufikshit/seviri-cpp-collocate"   # Satpy cross-checks
```

The first line installs the core; the second adds plotting and Parquet output; the third adds the Satpy cross-checks.
Core dependencies are numpy, pandas, xarray, h5py, h5netcdf, netCDF4, pyproj, requests and psutil. Python 3.10 or
later is required. `requirements-lock.txt` pins the exact environment the validation ran in.

## Inputs

**Points** (`--points`, a CSV or a DataFrame) use WGS84 coordinates. Extra columns are kept.

```
site_id,latitude,longitude,altitude_m
EPFL_COMMON_2011_20,47.4166,8.638,433
example_lusaka,-15.4167,28.2833,1279
```

`altitude_m` may be empty; the output then flags `altitude_missing`. To flag sites whose coordinates are uncertain, add
an optional `position_uncertain` or `position_uncertainty_m` column. The output carries the flag as
`position_uncertain`.

**CMLs** (`--cmls`) need `link_id,latitude_a,longitude_a,latitude_b,longitude_b`. These columns are optional:
- `sublink_id`, `frequency_ghz`, `polarization`, `cadence_s`;
- `length_km`, which is checked against the geodesic length;
- `altitude_a_m`, `altitude_b_m`.

## Credentials

This package never stores credentials. It takes them from the first of these sources that is available:
1. the `user=` and `password=` arguments; on the command line, `--user` with `--ask-password` (the password is not
   echoed);
2. the environment variables `CMSAF_USER` and `CMSAF_PASSWORD`;
3. a netrc entry `machine cmsaf.dwd.de login … password …` in `~/.netrc`, `%USERPROFILE%\_netrc`, or the file named by
   `NETRC=`.

URLs are logged and stored without user info.

## What `download` does

1. **Inventory.** It lists the order's TARs and checks **HTTP range support for each file**: a `Range: bytes=0-0`
   request must return 206. It then walks every TAR **header** with small range reads to build a member inventory
   (`inventory/<order>_members.csv`). Every header checksum and the end-of-archive marker are verified.
2. **Selective retrieval.** It fetches **only the requested scenes**, as byte ranges of their TAR. Partial files are
   resumable (`*.part`), and failed requests are retried with back-off. Each member is verified before it is renamed:
   - its size must equal the size in the TAR header;
   - its header is re-read and its checksum checked;
   - the HDF5 signature is checked;
   - **every compressed chunk is inflated**, and zlib verifies each deflate stream's Adler-32.

   The SHA-256 of each file is recorded in `scenes/manifest.csv`.
3. **Whole-TAR fallback.** Without range support, or with `mode="tar"`, it downloads whole TARs in parallel, resumable
   segments. It records the MD5, which is compared with an official list when one is given via `md5_file=`. It then
   verifies all members and extracts them by offset.
4. **Safety limits.** It stops before any transfer over 5 GiB unless `confirm_large=True` (`--yes-large`), and it
   checks free disk space first.

## What `extract` does

- **Speed:**
  - Each scene is **opened once**. All targets are served from **one read per variable**, over the union of the
    pixels needed.
  - The native-pixel lookup is **vectorised**. It uses each file's own projection attributes and axes; no grid is
    hard-coded.
  - Scenes run in a **process pool sized from the CPU count and available memory** (`workers="auto"`).
- **Incremental output.** Results are written per scene to `out/parts/`, with a manifest that holds a configuration
  digest. Re-running resumes, and never mixes parts made with another configuration. The final outputs are `points.nc`
  and `cmls.nc` (CF NetCDF4).
- **Genuine class codes.** `cph_ext` and `cph` are the CM SAF codes as stored:

  | code | 0 | 3 | 4 | 6 | 7 | 8 | 9 | −1 |
  |---|---|---|---|---|---|---|---|---|
  | `cph_ext` class | clear | water | supercooled | opaque ice | cirrus | overlap | overshooting convection | no valid pixel |

  The code table is checked against the file attributes on every scene. Basic `cph` is never substituted for
  `cph_ext`, and a file without `cph_ext` stops with an error.
- **Along CMLs:**
  - Categorical classes are reported as **length fractions, dominant class, dominant share and covered fraction**.
    They are never averaged.
  - Continuous variables are length-weighted means over valid samples, with their standard deviation.
  - The default strategy is length-weighted geodesic sampling, at about 20 samples per pixel spacing. Midpoint,
    nearest-valid, 3×3 neighbourhood and full per-pixel profiles are also available.
- **Time.** Each output has three times:
  - the nominal scene time;
  - the **effective observation time of the pixel** (nominal time plus the CM SAF scan-line acquisition time);
  - the start of the user interval that contains it. This is a floor, never a round to the nearest slot.
- **Tables.** `scc.to_table("out/points.nc")` gives a long table for downstream pipelines, with the integer codes kept.

## Parallax

Choose with `parallax="none" | "cth" | "sensitivity"`.

- **`cth`** is an exact line-of-sight correction using cloud-top height (CTH).
  - **How the pixel is chosen.** For each target it selects the pixel whose own cloud top, placed above the target,
    appears in that very pixel. This is a self-consistent inversion along the apparent-position trace. The highest
    consistent cloud is taken, i.e. the top of the column.
  - **Satellite position.** The file's actual satellite position is used.
  - **CTH source.** CPP files contain **no CTH**. Provide the matching CM SAF cloud-top (CTX) files with `cth_dir=`.
    Without CTH this mode refuses to run.
  - **Recorded per output:** the native pixel, the selected pixel, the CTH, the shift, the corrected cloud location,
    the inversion status, and whether the pixel stays the same under a ±1 km CTH perturbation.
- **`sensitivity`** reports the classes at the pixels that would carry a cloud top at prescribed heights (default
  0–14 km). It needs no CTH.

### CPP + CTX orders with the parallax correction (`parallax_pipeline`, since 0.3.0)

CTX (cloud-top height) is a separate CM SAF order. `parallax_pipeline.run` takes a table of orders
(`order_id, product (CPP|CTX), begin, end`) and:

1. downloads every TAR of every ready order into `raw_dir/<ORDER>/` (verified; **raw TARs are never deleted**;
   orders not ready yet are skipped and picked up on the next run);
2. pairs each CPP scene with the CTX scene of the same time;
3. processes a CPP TAR when all its scenes have CTX, or when the CTX orders for its days are complete (scenes still
   without CTX go to `missing_ctx.csv`), on all CPUs, several TARs per call;
4. `parallax_pipeline.assemble` builds `parallax_cth/points.nc`; `parallax_pipeline.table` gives one row per site and
   scene with `cph_ext` (corrected), `cph_ext_native` (uncorrected), `parallax_status`, `cth_m`, `parallax_shift_km`.

```python
from seviri_cpp_collocate import parallax_pipeline as pp
from seviri_cpp_collocate.cmsaf.auth import make_session
pp.run("orders.csv", "points.csv", raw_dir="raw", results_dir="results", session=make_session(pool=40))
pp.assemble("points.csv", "results")
```

[docs/METHODS.md](docs/METHODS.md) describes the algorithm and its uncertainty budget.
[docs/VALIDATION.md](docs/VALIDATION.md) gives the evidence.

## Verified example (genuine ORD73004 data)

This example ran on 10 verified scenes of order ORD73004 (CLAAS-3 ICDR CPP, Meteosat-11, January 2022). The targets
were 125 DISDRODB station coordinates and a 428-link CML network. Extraction took 10.8 s with 9 auto-detected workers,
plus 2.1 s of assembly.

```python
s = scc.extract("cmsaf/scenes", "out", points="disdrodb_stations.csv", cmls="links.csv",
                neighbourhood=True, profile=True)
scc.to_table(s["points_file"]).query("site_id == 'EPFL_COMMON_2011_20'")
```

```
site_id              time                observation_time         interval_start       pixel_row pixel_col geoloc_distance_km cph_ext cph  cot
EPFL_COMMON_2011_20  2022-01-12 00:00:00 2022-01-12 00:11:21.660  2022-01-12 00:00:00  393       2060      2.759              4       1    NaN
EPFL_COMMON_2011_20  2022-01-12 11:45:00 2022-01-12 11:56:21.660  2022-01-12 11:45:00  393       2060      2.759              0       0    0.0
```

The longest link is 78 km and crosses 29 pixels. At 12:00 its path is 63 % cirrus (7), 13 % opaque ice (6) and 7 %
water (3). The output gives `cph_ext_dominant = 7`, `cph_ext_dominant_share = 0.63` and
`cph_ext_covered_fraction = 1.0`.

![sites](docs/figures/F1_points_switzerland_20220112T1200.png)

The parallax figure uses a synthetic, forward-rendered cloud with 10 km tops. Native pixels are blue and CTH-corrected
pixels are red.

![parallax](docs/figures/F3_parallax_synthetic_cth.png)

**Validation summary** ([details](docs/VALIDATION.md)):
- Geolocation equals the CM SAF auxiliary lat/lon (max 1.6 µm) and PROJ (1e−16 rad).
- 125/125 station pixels and 875/875 parallax pixels equal an independent implementation.
- The CML path `cph` mode agrees with an independent extraction on 428/428 links.
- Range-retrieved scene files are byte-identical to conventional TAR extraction.

**Limitation:** the `cth` parallax mode is validated geometrically and on synthetic clouds. It has not yet been
validated on genuine CM SAF CTH, because the CPP order contains none.

## MTG Lightning Imager at sites, merged with 1-min DSD (`mtg_li`, since 0.2.0)

```bash
pip install "seviri-cpp-collocate[li,parquet] @ git+https://github.com/toufikshit/seviri-cpp-collocate"
```

`seviri_cpp_collocate.mtg_li` downloads **MTG LI-2-LFL (Lightning Flashes, EO:EUM:DAT:0691)** from the EUMETSAT Data
Store. Downloads are MD5-checked, and only the BODY netCDF of each 10-min product (about 300 KB) is kept. The module
then computes per-minute flash features at point sites and merges them with 1-min DISDRODB L2E.

**Why LFL.** It gives one record per flash: time in ms, position, radiance, duration, footprint, and group/event
counts. That allows exact 1-min bins and counts within any radius, from the smallest files of all LI products. The
accumulated products (AF/AFA/AFR) are 30-s, 2-km grids derived from the same flashes, and LGR/LEF are 5–12× larger.

**Features per minute.** Minute *t* holds *t* ≤ flash time < *t* + 60 s (UTC), the interval-start labels DISDRODB uses.

| variable | meaning |
|---|---|
| `li_n_flash_r{5,10,20,30,50}km` | flashes within the radius, without those flagged low-confidence |
| `li_n_flash_all_r*km` | all flashes; homogeneous over the whole record |
| `li_n_flash_noconf_r50km` | flashes without a confidence value |
| `li_nearest_flash_km` | distance to the nearest flash |
| `li_radiance_sum`, `li_footprint_px_sum`, `li_groups_sum`, `li_duration_ms_max` (within 20 km) | flash properties |
| `*_pm1min` | counts over [t − 1, t + 2) min, robust to a ±1-min label offset |
| `li_coverage` | fraction of the minute with LI data; 0 means the features are NaN, not 0 |
| `li_l1b_warning` | L1b warning flag |

**Flash quality.** `flash_filter_confidence`: 0 = high confidence of a true flash, 1 = low (LI L2 Format
Specification, EUM/MTG/SPE/10/0452). **LFL files from 2024 carry no confidence value (all fill).** Those flashes are
kept, and counted in `li_n_flash_noconf_r50km`.

**DSD.** `mtg_li.dsd` runs a pinned disdrodb (default 0.5.2) in its own virtual environment, with an isolated config
folder. For each station it runs download → L0 → L1 → L2E at 1 min, and skips raw files dated before the LI period.
The station metadata (private copy) is made valid for the pinned version, and every change is logged. Rain days use
L2E `R` at the theoretical fall velocity.

**Credentials.** The EUMETSAT API key and secret come from arguments, from `EUMETSAT_CONSUMER_KEY` /
`EUMETSAT_CONSUMER_SECRET`, or from `~/.eumdac/credentials` (`key,secret`). They are never printed or written.

```python
from seviri_cpp_collocate import mtg_li
from seviri_cpp_collocate.mtg_li import pipeline
tok = mtg_li.token()
status = pipeline.run_li(tok, sites, {"SITE": rain_days}, "li_raw", "li_parts")   # sites: site_id, latitude, longitude
li = pipeline.assemble_site("li_parts", "SITE")
pipeline.merge_and_write(l2e_1min, li, "out", "SITE")     # -> SITE__DSD_LI_1MIN.nc (+ .parquet)
```

## Licence and attribution

The code is under BSD-3-Clause. This package distributes **no CM SAF data**, except a 3712-value scan-time table
derived from the CM SAF CLAAS-3 auxiliary file (see `NOTICE`).

Products made with this package contain modified CM SAF data and must show **"Copyright (c) EUMETSAT"**. Please cite
CLAAS-3: https://doi.org/10.5676/EUM_SAF_CM/CLAAS/V003. Output files carry this attribution in their global
attributes.
