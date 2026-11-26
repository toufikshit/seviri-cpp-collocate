"""Per-scene results -> xarray Datasets (points: site x time; CMLs: cml x time), with CF-style attributes.

Categorical variables are never averaged: CML paths report class length fractions, the dominant class and the
covered fraction. Continuous variables use length weights over the samples with valid values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from pyproj import Geod

from ..satellite.cloud_classes import CPH_EXT_VALID
from ..satellite.parallax import STATUS
from .engine import CATEGORICAL, ExtractConfig, scene_interval

CPH_VALID = (0, 1, 2)
STATUS_ATTRS = dict(flag_values=np.array(list(STATUS), np.int8), flag_meanings=" ".join(STATUS.values()),
                    long_name="parallax inversion status of the selected pixel")


def _var_attrs(res, v, cfg):
    a = dict(res["var_attrs"].get(v, {}))
    a.pop("_FillValue", None)
    a.pop("scale_factor", None)
    a.pop("add_offset", None)
    a["source_variable"] = v
    if v in CATEGORICAL:
        a.pop("valid_range", None)
    return a


def _enc_values(gv, v):
    x, ok = gv
    if v in CATEGORICAL:
        return np.where(ok, x, -1).astype(np.int16)
    if x.dtype.kind in "iu":
        return np.where(ok, x, 0).astype(np.int32)
    return np.where(ok, x, np.nan).astype(np.float32)


def _time_vars(res, cfg):
    p = res["provenance"]
    return dict(
        source_file=("time", np.array([res["scene"]], dtype=object)),
        product_version=("time", np.array([str(p.get("product_version"))], dtype=object)),
        product_id=("time", np.array([str(p.get("id"))], dtype=object)),
        platform=("time", np.array([p.get("platform_id")], dtype=object)),
        record_status=("time", np.array([p.get("record_status", -9) if p.get("record_status") is not None else -9], np.int8)),
        subsatellite_lon=("time", np.array([p.get("subsatellite_lon") or np.nan], float)),
        georef_offset_corrected=("time", np.array([p.get("georef_offset_corrected", -9)], np.int8)),
        satellite_position_used=("time", np.array([res["sat_position"]], dtype=object)),
        grid_signature=("time", np.array([p.get("grid_signature")], dtype=object)),
    )


def points_dataset(res: dict, points: pd.DataFrame, cfg: ExtractConfig) -> xr.Dataset:
    out = res["points"]
    n = len(points)
    t = np.array([res["nominal_time"]], dtype="datetime64[ns]")
    S = ("site", "time")
    dv = {}
    for v in cfg.variables:
        dv[v] = (S, _enc_values(out["values"][v], v)[:, None], _var_attrs(res, v, cfg))
        if "native_values" in out:
            dv[f"{v}_native"] = (S, _enc_values(out["native_values"][v], v)[:, None],
                                 {**_var_attrs(res, v, cfg), "comment": "value at the uncorrected native pixel"})
    g = Geod(ellps="WGS84")
    dv["pixel_row"] = (S, out["row"][:, None], {"long_name": "row of the pixel used (0 = north)"})
    dv["pixel_col"] = (S, out["col"][:, None], {"long_name": "column of the pixel used (0 = west)"})
    dv["pixel_lat"] = (S, out["used_lat"][:, None], {"units": "degrees_north", "long_name": "centre of the pixel used"})
    dv["pixel_lon"] = (S, out["used_lon"][:, None], {"units": "degrees_east"})
    dv["native_row"] = (S, out["native_row"][:, None], {"long_name": "uncorrected native pixel row"})
    dv["native_col"] = (S, out["native_col"][:, None], {"long_name": "uncorrected native pixel column"})
    dv["native_pixel_lat"] = (S, out["native_lat"].astype(np.float64)[:, None], {"units": "degrees_north"})
    dv["native_pixel_lon"] = (S, out["native_lon"].astype(np.float64)[:, None], {"units": "degrees_east"})
    dv["geoloc_distance_km"] = (S, out["geoloc_km"][:, None], {"units": "km",
                                "long_name": "distance from the site to the native pixel centre"})
    dv["satellite_zenith_deg"] = (S, out["vza"][:, None], {"units": "degree"})
    obs, ivs = scene_interval(res["nominal_time"], out["scan_offset_s"], cfg)
    dv["observation_time"] = (S, obs.astype("datetime64[ns]")[:, None],
                              {"long_name": "effective SEVIRI scan time of the pixel used (nominal + scan offset)"})
    dv["scan_offset_s"] = (S, out["scan_offset_s"][:, None], {"units": "s",
                           "long_name": "observation_time minus nominal scene time"})
    dv["interval_start"] = (S, ivs.astype("datetime64[ns]")[:, None],
                            {"long_name": f"start of the {cfg.interval_minutes}-min user interval containing observation_time",
                             "comment": "floor of observation_time onto the interval grid; never rounded to the nearest slot"})
    if "px" in out:
        px = out["px"]
        dv["parallax_status"] = (S, px["status"][:, None], STATUS_ATTRS)
        dv["cth_m"] = (S, px["cth"].astype(np.float32)[:, None], {"units": "m",
                       "long_name": "cloud-top height of the selected pixel", "reference": cfg.cth_reference})
        dv["parallax_mismatch_px"] = (S, px["mismatch"].astype(np.float32)[:, None], {"units": "pixel"})
        dv["parallax_n_consistent"] = (S, px["n_consistent"][:, None], {})
        dv["parallax_cth_spread_m"] = (S, px["cth_spread"][:, None], {"units": "m"})
        dv["parallax_stable"] = (S, px["stable"].astype(np.int8)[:, None],
                                 {"long_name": f"selected pixel unchanged for CTH +/- {cfg.cth_perturbation_m:g} m"})
        dv["cloud_true_lat"] = (S, px["true_lat"][:, None], {"units": "degrees_north",
                                "long_name": "parallax-corrected ground location of the cloud seen in the selected pixel"})
        dv["cloud_true_lon"] = (S, px["true_lon"][:, None], {"units": "degrees_east"})
        lat = points.latitude.to_numpy(float)
        lon = points.longitude.to_numpy(float)
        ok = np.isfinite(px["true_lat"])
        _, _, dd = g.inv(lon, lat, np.where(ok, px["true_lon"], lon), np.where(ok, px["true_lat"], lat))
        dv["cloud_true_offset_km"] = (S, np.where(ok, np.asarray(dd) / 1e3, np.nan).astype(np.float32)[:, None], {"units": "km"})
        okn = np.isfinite(out["native_lat"]) & np.isfinite(out["used_lat"])
        _, _, sh = g.inv(np.where(okn, out["native_lon"], 0.0), np.where(okn, out["native_lat"], 0.0),
                         np.where(okn, out["used_lon"], 0.0), np.where(okn, out["used_lat"], 0.0))
        dv["parallax_shift_km"] = (S, np.where(okn, np.asarray(sh) / 1e3, np.nan).astype(np.float32)[:, None],
                                   {"units": "km", "long_name": "distance from the native to the selected pixel centre"})
    if "sens" in out:
        H = np.asarray(cfg.sensitivity_heights_m, float)
        S3 = ("site", "time", "cloud_height")
        dv["sens_row"] = (S3, out["sens"]["row"][:, None, :], {})
        dv["sens_col"] = (S3, out["sens"]["col"][:, None, :], {})
        for v, gv in out["sens"]["values"].items():
            dv[f"{v}_sens"] = (S3, _enc_values(gv, v).reshape(n, -1)[:, None, :],
                               {**_var_attrs(res, v, cfg), "long_name": f"{v} at the pixel that would carry a cloud top at cloud_height"})
        ce = _enc_values(out["sens"]["values"]["cph_ext"], "cph_ext").reshape(n, -1)
        dv["sens_n_classes"] = (S, np.array([len(set(r[r >= 0].tolist())) for r in ce], np.int8)[:, None], {})
    if "nbr" in out:
        S3 = ("site", "time", "neighbour")
        for v, gv in out["nbr"].items():
            dv[f"{v}_nbr"] = (S3, _enc_values(gv, v).reshape(out["nbr_shape"])[:, None, :], _var_attrs(res, v, cfg))
        ce = _enc_values(out["nbr"]["cph_ext"], "cph_ext").reshape(out["nbr_shape"])
        centre = ce[:, 4:5]
        dv["nbr_same_class_fraction"] = (S, (((ce == centre) & (ce >= 0)).sum(1) / np.maximum((ce >= 0).sum(1), 1)).astype(np.float32)[:, None], {})
        dv["nbr_n_classes"] = (S, np.array([len(set(r[r >= 0].tolist())) for r in ce], np.int8)[:, None], {})
    dv.update(_time_vars(res, cfg))
    coords = dict(time=("time", t), site_id=("site", points.site_id.to_numpy(object)),
                  latitude=("site", points.latitude.to_numpy(float)), longitude=("site", points.longitude.to_numpy(float)),
                  altitude_m=("site", points.altitude_m.to_numpy(float)),
                  position_uncertain=("site", points.position_uncertain.to_numpy(np.int8)))
    if "sens" in out:
        coords["cloud_height"] = ("cloud_height", np.asarray(cfg.sensitivity_heights_m, float), {"units": "m",
                                  "long_name": "prescribed cloud-top height above the site"})
    if "nbr" in out:
        coords["neighbour_drow"] = ("neighbour", np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], np.int8))
        coords["neighbour_dcol"] = ("neighbour", np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], np.int8))
    return xr.Dataset(dv, coords=coords)


def _wsum(owner, w, n):
    return np.bincount(owner, w, minlength=n)


def cmls_dataset(res: dict, cmls: pd.DataFrame, samples, n_per_link, cfg: ExtractConfig):
    """Aggregate path samples per link. Returns (Dataset, profile DataFrame or None)."""
    out = res["paths"]
    n = len(cmls)
    own, w = samples.owner, samples.weight
    t = np.array([res["nominal_time"]], dtype="datetime64[ns]")
    S = ("cml", "time")
    dv = {}
    for v in cfg.variables:
        x = _enc_values(out["values"][v], v)
        ok = out["values"][v][1]
        if v in CATEGORICAL:
            classes = CPH_EXT_VALID if v == "cph_ext" else CPH_VALID
            fr = np.stack([_wsum(own, w * ((x == c) & ok), n) for c in classes], 1)
            cov = _wsum(own, w * ok, n)
            dom_i = np.argmax(fr, 1)
            dom = np.where(cov > 0, np.asarray(classes)[dom_i], -1).astype(np.int16)
            with np.errstate(invalid="ignore", divide="ignore"):
                p = fr / cov[:, None]
                ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), 1)
            ties = (np.sort(fr, 1)[:, -1] == np.sort(fr, 1)[:, -2]) & (cov > 0) if len(classes) > 1 else np.zeros(n, bool)
            dim = f"{v}_class"
            dv[f"{v}_fraction"] = (("cml", "time", dim), fr.astype(np.float32)[:, None, :],
                                   {"long_name": f"fraction of the path length in each {v} class",
                                    "comment": "denominator = total path length; sum over classes = covered fraction"})
            dv[f"{v}_covered_fraction"] = (S, cov.astype(np.float32)[:, None], {"long_name": f"path fraction with a valid {v}"})
            dv[f"{v}_dominant"] = (S, dom[:, None], {**_var_attrs(res, v, cfg),
                                   "long_name": f"class covering the largest path length ({v}); -1 if no valid pixel"})
            with np.errstate(invalid="ignore", divide="ignore"):
                dv[f"{v}_dominant_share"] = (S, np.where(cov > 0, fr.max(1) / cov, np.nan).astype(np.float32)[:, None],
                                             {"long_name": "dominant class length / covered length"})
            dv[f"{v}_n_classes"] = (S, (fr > 0).sum(1).astype(np.int8)[:, None], {})
            dv[f"{v}_entropy"] = (S, np.where(cov > 0, ent, np.nan).astype(np.float32)[:, None], {"units": "nat"})
            dv[f"{v}_dominant_tie"] = (S, ties.astype(np.int8)[:, None], {})
        elif x.dtype.kind == "f":
            okf = ok & np.isfinite(x)
            sw = _wsum(own, w * okf, n)
            m = _wsum(own, w * np.where(okf, x, 0.0), n)
            m2 = _wsum(own, w * np.where(okf, x.astype(float) ** 2, 0.0), n)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = m / sw
                sd = np.sqrt(np.maximum(m2 / sw - mean ** 2, 0.0))
            dv[v] = (S, mean.astype(np.float32)[:, None], {**_var_attrs(res, v, cfg),
                     "cell_methods": "path: mean (length-weighted over valid samples)"})
            dv[f"{v}_std"] = (S, sd.astype(np.float32)[:, None], {"long_name": f"length-weighted std of {v} along the path"})
            dv[f"{v}_valid_fraction"] = (S, sw.astype(np.float32)[:, None], {})
    # geometry / heterogeneity diagnostics
    key = np.where(out["row"] >= 0, out["row"].astype(np.int64) * 10000 + out["col"], -1)
    pk = pd.DataFrame({"o": own, "k": key})
    npx = pk[pk.k >= 0].drop_duplicates().groupby("o").size().reindex(range(n), fill_value=0).to_numpy()
    dv["n_pixels"] = (S, npx.astype(np.int16)[:, None], {"long_name": "number of distinct pixels crossed by the path"})
    dv["path_satellite_zenith_deg"] = (S, (_wsum(own, w * out["vza"], n)).astype(np.float32)[:, None], {"units": "degree"})
    off = out["scan_offset_s"].astype(float)
    okt = np.isfinite(off)
    sw = _wsum(own, w * okt, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        moff = _wsum(own, w * np.where(okt, off, 0.0), n) / sw
    mn = pd.Series(np.where(okt, off, np.nan)).groupby(own).min().reindex(range(n)).to_numpy()
    mx = pd.Series(np.where(okt, off, np.nan)).groupby(own).max().reindex(range(n)).to_numpy()
    obs, ivs = scene_interval(res["nominal_time"], moff, cfg)
    dv["observation_time"] = (S, obs.astype("datetime64[ns]")[:, None],
                              {"long_name": "length-weighted mean scan time of the path samples"})
    dv["scan_offset_s"] = (S, moff.astype(np.float32)[:, None], {"units": "s"})
    dv["scan_offset_min_s"] = (S, mn.astype(np.float32)[:, None], {"units": "s"})
    dv["scan_offset_max_s"] = (S, mx.astype(np.float32)[:, None], {"units": "s"})
    dv["interval_start"] = (S, ivs.astype("datetime64[ns]")[:, None], {"comment": "interval containing observation_time (floor)"})
    if "px" in out:
        st = out["px"]["status"]
        for code, nm in STATUS.items():
            if nm in ("native",):
                continue
            dv[f"parallax_{nm}_fraction"] = (S, _wsum(own, w * (st == code), n).astype(np.float32)[:, None], {})
        dv["parallax_stable_fraction"] = (S, _wsum(own, w * out["px"]["stable"], n).astype(np.float32)[:, None], {})
        g = Geod(ellps="WGS84")
        lat = samples.lat
        lon = samples.lon
        tl, tn = out["px"]["true_lat"], out["px"]["true_lon"]
        okp = np.isfinite(tl)
        _, _, dd = g.inv(lon, lat, np.where(okp, tn, lon), np.where(okp, tl, lat))
        with np.errstate(invalid="ignore", divide="ignore"):
            dv["cloud_true_offset_km_mean"] = (S, (_wsum(own, w * okp * np.asarray(dd) / 1e3, n) /
                                                   _wsum(own, w * okp, n)).astype(np.float32)[:, None], {"units": "km"})
        shifted = (out["row"] != out["native_row"]) | (out["col"] != out["native_col"])
        dv["parallax_shifted_fraction"] = (S, _wsum(own, w * shifted, n).astype(np.float32)[:, None],
                                           {"long_name": "path fraction whose selected pixel differs from the native pixel"})
        for v in CATEGORICAL:
            if v in cfg.variables and "native_values" in out:
                x = _enc_values(out["native_values"][v], v)
                ok = out["native_values"][v][1]
                classes = CPH_EXT_VALID if v == "cph_ext" else CPH_VALID
                fr = np.stack([_wsum(own, w * ((x == c) & ok), n) for c in classes], 1)
                dv[f"{v}_fraction_native"] = (("cml", "time", f"{v}_class"), fr.astype(np.float32)[:, None, :],
                                              {"long_name": f"{v} path fractions at the uncorrected pixels"})
    if "sens" in out:
        H = np.asarray(cfg.sensitivity_heights_m, float)
        ce = _enc_values(out["sens"]["values"]["cph_ext"], "cph_ext").reshape(samples.n, -1)
        doms, chg = [], []
        for k in range(H.size):
            fr = np.stack([_wsum(own, w * (ce[:, k] == c), n) for c in CPH_EXT_VALID], 1)
            cov = fr.sum(1)
            doms.append(np.where(cov > 0, np.asarray(CPH_EXT_VALID)[np.argmax(fr, 1)], -1))
            chg.append(_wsum(own, w * ((ce[:, k] != ce[:, 0]) & (ce[:, k] >= 0) & (ce[:, 0] >= 0)), n))
        S3 = ("cml", "time", "cloud_height")
        dv["cph_ext_dominant_sens"] = (S3, np.stack(doms, 1).astype(np.int16)[:, None, :], {})
        dv["sens_changed_fraction"] = (S3, np.stack(chg, 1).astype(np.float32)[:, None, :],
                                       {"long_name": "path fraction whose cph_ext differs from the height-0 pixel"})
    mp = res.get("midpoints")
    if mp is not None:
        for v in cfg.variables:
            dv[f"{v}_midpoint"] = (S, _enc_values(mp["values"][v], v)[:, None], _var_attrs(res, v, cfg))
        dv["midpoint_row"] = (S, mp["row"][:, None], {})
        dv["midpoint_col"] = (S, mp["col"][:, None], {})
        if "nearest_valid" in mp:
            nv = mp["nearest_valid"]
            dv["cph_ext_nearest_valid"] = (S, _enc_values(nv["values"]["cph_ext"], "cph_ext")[:, None], _var_attrs(res, "cph_ext", cfg))
            dv["nearest_valid_distance_px"] = (S, nv["dist_px"].astype(np.float32)[:, None], {"units": "pixel"})
        if "nbr" in mp:
            S3 = ("cml", "time", "neighbour")
            dv["cph_ext_midpoint_nbr"] = (S3, _enc_values(mp["nbr"]["cph_ext"], "cph_ext").reshape(mp["nbr_shape"])[:, None, :],
                                          _var_attrs(res, "cph_ext", cfg))
    dv.update(_time_vars(res, cfg))
    coords = dict(time=("time", t), cml_key=("cml", cmls.cml_key.to_numpy(object)),
                  link_id=("cml", cmls.link_id.to_numpy(object)),
                  latitude_a=("cml", cmls.latitude_a.to_numpy(float)), longitude_a=("cml", cmls.longitude_a.to_numpy(float)),
                  latitude_b=("cml", cmls.latitude_b.to_numpy(float)), longitude_b=("cml", cmls.longitude_b.to_numpy(float)),
                  length_km=("cml", cmls.length_geodesic_km.to_numpy(float)), n_samples=("cml", np.asarray(n_per_link, np.int32)),
                  cph_ext_class=("cph_ext_class", np.array(CPH_EXT_VALID, np.int16)),
                  cph_class=("cph_class", np.array(CPH_VALID, np.int16)))
    for c in ("sublink_id", "frequency_ghz", "polarization"):
        if c in cmls.columns:
            coords[c] = ("cml", cmls[c].to_numpy())
    if "sens" in out:
        coords["cloud_height"] = ("cloud_height", np.asarray(cfg.sensitivity_heights_m, float), {"units": "m"})
    if mp is not None and "nbr" in mp:
        coords["neighbour_drow"] = ("neighbour", np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], np.int8))
        coords["neighbour_dcol"] = ("neighbour", np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], np.int8))
    ds = xr.Dataset(dv, coords=coords)
    prof = None
    if cfg.cml_profile:
        df = pd.DataFrame({"cml": own, "row": out["row"], "col": out["col"], "weight": w})
        for v in cfg.variables:
            df[v] = _enc_values(out["values"][v], v)
        if "px" in out:
            df["parallax_status"] = out["px"]["status"]
        aggs = {"weight": "sum", **{v: "first" for v in cfg.variables}}
        if "parallax_status" in df:
            aggs["parallax_status"] = "max"
        prof = df.groupby(["cml", "row", "col"], sort=False).agg(aggs).reset_index()
        prof.insert(0, "cml_key", cmls.cml_key.to_numpy(object)[prof.cml.to_numpy()])
        prof.insert(1, "time", res["nominal_time"])
        prof = prof.rename(columns={"weight": "length_fraction"})
    return ds, prof
