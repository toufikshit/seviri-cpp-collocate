# Methods: geolocation, scan time, parallax and path aggregation

This document describes what `seviri-cpp-collocate` computes. The evidence for each statement is in
[VALIDATION.md](VALIDATION.md).

## 1. Native grid and geolocation

Each CM SAF CLAAS-3 level-2 file stores its data in SEVIRI image coordinates. Navigation uses only that file's own
metadata:
- the `projection` variable: `grid_mapping_name = geostationary`, `semi_major_axis`, `semi_minor_axis`,
  `perspective_point_height`, `longitude_of_projection_origin`, and `sweep_angle_axis = y`;
- the `x` / `y` axes (scanning angles in radians).

Nothing about the grid is hard-coded. A file with another sub-satellite longitude (for example IODC at 41.5° E), a
different extent or a different spacing is navigated correctly. Files with a different sweep axis, non-uniform axes or a
non-geostationary mapping are rejected.

**Forward model.** For an ECEF point P, rotated so that the satellite meridian is x, with Rs = a + h:

    x = atan( Py / (Rs − Px) )
    y = atan( Pz / hypot(Py, Rs − Px) )

For points on the ellipsoid this is PROJ `+proj=geos +sweep=y`. The same formula is valid for points *above* the
ellipsoid, such as cloud tops, which the parallax correction needs.

**Pixel lookup.** A location belongs to the pixel whose centre angles (the axis values) are nearest on both axes:
`col = rint((x − x0)/dx)` and `row = rint((y − y0)/dy)`. The lookup is vectorised over all targets. Orientation is
taken from the axes: in CLAAS-3, row 0 is north and column 0 is west. The centre of pixel (1856, 1856) is the
sub-satellite point.

**Validity.** A pixel is valid only if all of these hold:
- the point is visible from the satellite;
- the index is inside the stored grid (it is never clipped to an edge pixel);
- the pixel centre lies on the Earth disk.

The disk test uses the PROJ inverse algorithm. Invalid targets get row/col = −1 and fill values.

**Pre-December-2017 shift.** Until December 2017, level 1.5 data carried a 1.5 km (half-pixel) shift. CM SAF
compensates for it in the file axes (`georef_offset_corrected = 0`), so no extra shift is applied. Applying one was
the error found in an earlier DISDRODB extraction.

## 2. Scan time

The scene's nominal time is the `time` variable. When a file is opened, it is checked to equal `time_coverage_start`;
a mismatch is an error.

SEVIRI scans from south to north during the 15-minute repeat cycle. The CM SAF CLAAS-3 auxiliary file gives
`acq_time` in "seconds since nominal scan timestamp" for every pixel. On the auxiliary file:
- `acq_time` is constant along each image row;
- it is identical for both `georef_offset_corrected` grids;
- it advances in steps of about 0.6 s every three rows, because SEVIRI scans three lines per mirror step;
- it ranges from 26.8 s at the southern disk edge, through 388.3 s at the equator, to 749.9 s at the northern edge.

The per-row table is shipped as `data/acq_time_by_row.csv`.

For every output:
- `observation_time` = nominal time + `acq_time[row of the pixel used]`;
- `scan_offset_s` = `observation_time` − nominal time.

**Matching to user intervals.** User intervals are `[start, start + N min)`, and `interval_start` is the **floor** of
`observation_time` onto that grid. Observations are never rounded to the nearest slot. For example, a European pixel of
the 12:00 scene, observed at about 12:11, stays in the 12:00–12:15 interval.

**CMLs.** For a CML, `observation_time` is the length-weighted mean over the path samples. `scan_offset_min_s` and
`scan_offset_max_s` give the spread, which is a few seconds for links shorter than 100 km.

## 3. Parallax

### 3.1 Forward geometry: where does a cloud top appear?

Take a cloud top C at geodetic height H above a ground target T. The satellite S sees C along the ray S→C.

The level-2 grid geolocates pixels on the ellipsoid surface (h = 0). The pixel that shows C is therefore the pixel
containing the *apparent position* A. A is the first intersection of the ray S→C with the ellipsoid, found by solving
a quadratic in closed form.

Two satellite positions are involved:
- **S is the actual satellite position** from the file (`subsatellite_lon/lat/alt`). For the 2022-01-12 12:00 scene
  this is −0.451° E, −0.160° N, 35 788.7 km.
- **A is mapped to the grid with the nominal projection,** because the level 1.5 image is rectified to it.

Using the actual rather than the nominal position moves the apparent position of a 10 km cloud by up to 0.61 km on the
125 DISDRODB stations (measured).

A lies on the far side of T as seen from the sub-satellite point, at a distance of roughly H·tan(VZA). That is about
15 km for H = 10 km at 50° N. Measured examples are in VALIDATION.md.

The model ignores refraction (at most tens of metres) and the geoid–ellipsoid separation (heights are treated as above
the ellipsoid). The geoid term is part of the error budget below.

### 3.2 Inversion: which pixel carries the cloud that is over the target?

A CTH field is given on the native grid. For each pixel p, h_p is the cloud-top height seen in that pixel, at p's
apparent position. The cloud over T is in a pixel that is **self-consistent**:

    pixel( A(T, h_p) ) == p

That is, a cloud top of height h_p above T would appear exactly in p.

**Candidate set.** Pixels that are not on the *apparent-position trace* {pixel(A(T, h)) : 0 ≤ h ≤ 20 km} cannot be
self-consistent. The trace is computed at 250 m height steps. Each step moves A by at most about 0.1 pixel at MSG
resolution, so no pixel along the trace is skipped.

**Speed.** The apparent position is evaluated exactly per unique native pixel. A sample's own sub-pixel offset is then
added; the height-induced displacement field varies on scales of hundreds of kilometres. Linear interpolation between
the 250 m nodes reproduces the direct computation to better than 0.001 pixel (unit test).

**Selection rules,** in order:

| status | rule | pixel used |
|---|---|---|
| `corrected` | at least one self-consistent cloudy pixel | the **highest** consistent cloud top, i.e. the top of the column over T. The number of distinct consistent pixels and their CTH spread are reported. |
| `clear` | no consistent cloudy pixel, and the native pixel has no CTH | native pixel (clear sky over T) |
| `near_consistent` | no exact match; nearest cloudy candidate within 1 pixel (apparent-position mismatch) | that candidate (flagged) |
| `unresolved` | none of the above, e.g. T hidden under a displaced cloud | native pixel (flagged) |

Categorical codes are never interpolated: the output is always the code of one selected pixel. Without CTH,
`parallax='cth'` raises `MissingCTHError`. A scene whose CTH file is missing **fails** and is recorded in the manifest;
it is not processed natively.

**Diagnostics per output:**
- `native_row/col` and `pixel_row/col` (the source pixel);
- `parallax_shift_km` (native centre to selected centre);
- `cth_m`;
- `cloud_true_lat/lon`: the corrected location, i.e. the ground point under the cloud top seen in the selected pixel,
  computed by Newton iteration along the line of sight;
- `cloud_true_offset_km`: the distance from the target to that point;
- `parallax_mismatch_px` and `parallax_n_consistent`;
- `parallax_stable`: whether the same pixel is selected when CTH is perturbed by ±`cth_perturbation_m` (default
  ±1000 m).

### 3.3 Modes

- `none`: native pixels. This is the default, and the only mode that needs nothing beyond CPP.
- `cth`: the inversion above. It needs cloud-top height. **CPP files do not contain CTH**: it is in the separate
  CM SAF cloud-top product (CLAAS-3 `CTX`, variable `cth`) on the same grid. `cth_dir` points to such files. Their
  navigation must equal the CPP scene's, and units are converted from the `units` attribute (m or km).
  `cth_reference` is `sea_level` (default) or `ground`.
- `sensitivity`: for prescribed heights (default 0, 1, 2, 4, …, 14 km above the target ground), this mode gives the
  pixel that would carry a cloud top at that height, and the `cph_ext` and `cph` found there. It needs no CTH and shows
  how much the class at a site depends on the unknown cloud height.

### 3.4 Uncertainty

The displacement error is dominated by the CTH error:

| source | effect on the apparent position |
|---|---|
| CTH error σ_H | ≈ σ_H·tan(VZA), e.g. 1 km → 1.2 km at 50° N and 0.4 km at 20° N. This dominates: CLAAS CTH uncertainties are typically 1–2 km and larger for thin cirrus. |
| geoid vs ellipsoid (up to ±100 m height) | ≤ 0.2 km |
| actual vs nominal satellite position (handled) | up to 0.6 km if ignored, for 10 km clouds |
| spherical vs ellipsoidal Earth (Satpy) | ≤ 0.39 km at H = 10 km for VZA < 75°; ≤ 1.1 % of the displacement |
| interpolation of the height profile | < 0.001 pixel |
| pixel quantisation | ±0.5 pixel (3 km at the sub-satellite point, ~5–6 km N–S over Europe) |

`parallax_stable` and the `sensitivity` mode expose the CTH-error term per output.

## 4. Points

The input is `site_id, latitude, longitude[, altitude_m]` in WGS84; extra columns are kept. A missing altitude is
flagged (`altitude_missing`), and `position_uncertain` is set from the optional columns `position_uncertain`,
`position_flag` or `position_uncertainty_m > 1000`.

The uncorrected pixel is the native pixel of the site at h = 0, the standard CM SAF geolocation. The parallax trace
starts at the site's terrain height.

The optional 3×3 neighbourhood reports the neighbour codes, the fraction of neighbours equal to the centre, and the
number of classes.

## 5. CMLs

1. **Endpoints.** They are checked for valid ranges, duplicates and near-identical positions. Lengths over 100 km are
   flagged, and the stated length is compared with the geodesic one.
2. **Sampling.** The path is split into N equal geodesic segments on WGS84 (`pyproj.Geod`), with one sample per segment
   midpoint and weight 1/N. N = clip(ceil(L / step), 20, 5000), with step = (local pixel spacing at the midpoint) /
   `samples_per_pixel` (default 20, i.e. about 150–300 m).
3. **Pixels.** Each sample is assigned to its native pixel (or its parallax-selected pixel). A pixel's weight is its
   share of the path length.
4. **Aggregation.** This is the **default strategy: length-weighted.**
   - Categorical `cph_ext` and `cph`:
     - `<var>_fraction[class]`: the fraction of the total path length in each class;
     - `<var>_covered_fraction`: the fraction with a valid code;
     - `<var>_dominant`: the class with the largest length;
     - `_dominant_share`: that class's length relative to the covered length;
     - `_n_classes`, `_entropy` and `_dominant_tie`.

     Class codes are never averaged.
   - Continuous variables: the length-weighted mean over valid samples, plus `_std` and `_valid_fraction`.
5. **Other strategies, always included:**
   - `<var>_midpoint`: the pixel at the geodesic midpoint;
   - `cph_ext_nearest_valid`: the nearest pixel with a valid code within 2 pixels of the midpoint, with its distance;
   - `cph_ext_midpoint_nbr`: the 3×3 neighbourhood around the midpoint, when `neighbourhood=True`;
   - the full per-pixel profile (`profile=True` → `cml_profiles.parquet`).
6. **Diagnostics:** `n_pixels`, `path_satellite_zenith_deg`, the scan-time spread and, with parallax, the path fraction
   per parallax status.

## 6. Output format

`points.nc` has dimensions (site, time) and `cmls.nc` has dimensions (cml, time[, class]). Time is the nominal scene
time.

Integer class codes keep CM SAF's fill value −1 as a CF `_FillValue`. With default xarray decoding they therefore become
floats with NaN; open with `mask_and_scale=False` to keep integers.

Per time step, the files record:
- `source_file`, `product_version`, `product_id` (DOI), `platform`, `record_status`, `subsatellite_lon`,
  `georef_offset_corrected`, `grid_signature` and `satellite_position_used`.

Global attributes record:
- the software version, the full configuration (JSON) and its digest;
- the parallax mode and CTH source;
- the CM SAF/EUMETSAT attribution.

The package does no k–R fitting, applies no rain thresholds and has no model coefficients. Extraction is separate from
calibration.
