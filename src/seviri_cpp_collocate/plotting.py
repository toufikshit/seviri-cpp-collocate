"""Validation/overview maps: cph_ext pixels, uncorrected vs corrected pixels, sites, CML paths, CTH contours and
parallax displacement vectors. Requires ``matplotlib`` (``pip install seviri-cpp-collocate[plot]``)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

CPH_EXT_COLORS = {0: ("#f2f2f2", "clear"), 3: ("#3b8bd4", "water"), 4: ("#7fd3e6", "supercooled"),
                  6: ("#b06ad8", "opaque_ice"), 7: ("#f2c14e", "cirrus"), 8: ("#e07b39", "overlap"),
                  9: ("#c0392b", "overshooting_conv")}


def _pixel_corners(grid, r0, r1, c0, c1):
    """Lat/lon of pixel corners for rows r0..r1-1, cols c0..c1-1 (shape (nr+1, nc+1))."""
    xs = grid.x[0] + (np.arange(c0, c1 + 1) - 0.5) * grid.dx
    ys = grid.y[0] + (np.arange(r0, r1 + 1) - 0.5) * grid.dy
    X, Y = np.meshgrid(xs, ys)
    return grid.inverse(X, Y)


def _outline(ax, grid, r, c, **kw):
    la, lo = _pixel_corners(grid, r, r + 1, c, c + 1)
    ax.plot([lo[0, 0], lo[0, 1], lo[1, 1], lo[1, 0], lo[0, 0]], [la[0, 0], la[0, 1], la[1, 1], la[1, 0], la[0, 0]], **kw)


def plot_map(result, scene=None, out=None, time=None, kind=None, margin_px: int = 6, cth_dir=None,
             max_targets: int = 400, title=None, ax=None):
    """Draw one time step of a ``points.nc``/``cmls.nc`` result (path or Dataset), optionally over a scene."""
    import matplotlib
    if out is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    import xarray as xr

    from .satellite.product_reader import Scene

    ds = xr.load_dataset(result, mask_and_scale=False, engine="h5netcdf") if isinstance(result, (str, Path)) else result
    kind = kind or ("points" if "site" in ds.dims else "cmls")
    ti = 0 if time is None else int(np.argmin(np.abs(ds.time.values - np.datetime64(time))))
    d = ds.isel(time=ti)
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 8))
    sc = None
    if scene is not None:
        sc = Scene(scene)
    if kind == "points":
        lat, lon = d.latitude.values, d.longitude.values
        rows = np.concatenate([d.native_row.values, d.pixel_row.values])
        cols = np.concatenate([d.native_col.values, d.pixel_col.values])
    else:
        lat = np.concatenate([d.latitude_a.values, d.latitude_b.values])
        lon = np.concatenate([d.longitude_a.values, d.longitude_b.values])
        rows = d.midpoint_row.values if "midpoint_row" in d else np.array([])
        cols = d.midpoint_col.values if "midpoint_col" in d else np.array([])
    if sc is not None:
        g = sc.grid
        rr, cc, ok = g.latlon_to_pixel(lat, lon)
        allr = np.concatenate([rr[ok], rows[rows >= 0]])
        allc = np.concatenate([cc[ok], cols[cols >= 0]])
        r0, r1 = max(0, allr.min() - margin_px), min(g.shape[0], allr.max() + margin_px + 1)
        c0, c1 = max(0, allc.min() - margin_px), min(g.shape[1], allc.max() + margin_px + 1)
        if (r1 - r0) * (c1 - c0) <= 2_000_000 and "cph_ext" in sc.variables:
            la, lo = _pixel_corners(g, r0, r1, c0, c1)
            ce = sc.h5["cph_ext"][0, r0:r1, c0:c1].astype(float)
            ce[ce < 0] = np.nan
            codes = list(CPH_EXT_COLORS)
            cmap = ListedColormap([CPH_EXT_COLORS[k][0] for k in codes])
            norm = BoundaryNorm(np.array(codes + [10]) - 0.5, cmap.N)
            lo_m = np.ma.masked_invalid(lo)
            la_m = np.ma.masked_invalid(la)
            ax.pcolormesh(lo_m, la_m, np.ma.masked_invalid(ce), cmap=cmap, norm=norm, shading="flat", alpha=0.85,
                          edgecolors="#ffffff", linewidth=0.15)
            handles = [Patch(color=CPH_EXT_COLORS[k][0], label=f"{k} {CPH_EXT_COLORS[k][1]}") for k in codes]
            leg = ax.legend(handles=handles, title="cph_ext", loc="lower left", fontsize=7, title_fontsize=8)
            ax.add_artist(leg)
        if cth_dir is not None:
            from .extraction.cth import CTHDirectory
            look, _, h = CTHDirectory(cth_dir).for_scene(sc)
            R, Cc = np.mgrid[r0:r1, c0:c1]
            z = look(R.ravel(), Cc.ravel()).reshape(R.shape) / 1000.0
            cla, clo = g.pixel_center(R, Cc)
            cs = ax.contour(clo, cla, z, levels=[2, 4, 6, 8, 10, 12], colors="k", linewidths=0.6)
            ax.clabel(cs, fmt="%d km", fontsize=6)
            if h is not None:
                h.close()
    if kind == "points":
        n = min(d.sizes["site"], max_targets)
        ax.scatter(d.longitude.values[:n], d.latitude.values[:n], marker="^", s=40, c="k", zorder=5, label="site")
        if sc is not None:
            for i in range(n):
                if d.native_row.values[i] >= 0:
                    _outline(ax, sc.grid, int(d.native_row.values[i]), int(d.native_col.values[i]), color="#1f4e9c", lw=1.2)
                if d.pixel_row.values[i] >= 0 and (d.pixel_row.values[i] != d.native_row.values[i] or
                                                   d.pixel_col.values[i] != d.native_col.values[i]):
                    _outline(ax, sc.grid, int(d.pixel_row.values[i]), int(d.pixel_col.values[i]), color="#c0392b", lw=1.6)
        if "pixel_lat" in d and "native_pixel_lat" in d:
            dx = d.pixel_lon.values[:n] - d.native_pixel_lon.values[:n]
            dy = d.pixel_lat.values[:n] - d.native_pixel_lat.values[:n]
            m = np.isfinite(dx) & ((np.abs(dx) > 0) | (np.abs(dy) > 0))
            if m.any():
                ax.quiver(d.native_pixel_lon.values[:n][m], d.native_pixel_lat.values[:n][m], dx[m], dy[m],
                          angles="xy", scale_units="xy", scale=1, color="#c0392b", width=0.004, zorder=6,
                          label="native -> corrected pixel")
        for i in range(min(n, 30)):
            ax.annotate(str(d.site_id.values[i]), (d.longitude.values[i], d.latitude.values[i]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    else:
        n = min(d.sizes["cml"], max_targets)
        for i in range(n):
            ax.plot([d.longitude_a.values[i], d.longitude_b.values[i]], [d.latitude_a.values[i], d.latitude_b.values[i]],
                    color="k", lw=1.0, zorder=5)
    ax.plot([], [], color="#1f4e9c", lw=1.2, label="native (uncorrected) pixel")
    ax.plot([], [], color="#c0392b", lw=1.6, label="corrected / selected pixel")
    ax.set_xlabel("longitude (deg E)")
    ax.set_ylabel("latitude (deg N)")
    mlat = np.nanmean(lat)
    ax.set_aspect(1.0 / max(np.cos(np.radians(mlat)), 0.1))
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title(title or f"{kind}: {np.datetime_as_string(d.time.values, unit='m')} UTC "
                 f"(parallax={ds.attrs.get('parallax_mode', '?')})", fontsize=9)
    ax.text(0.99, 0.01, "Contains modified CM SAF data, (c) EUMETSAT", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=6, color="#555555")
    if sc is not None:
        sc.close()
    if out is not None and fig is not None:
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(out)
    return ax
