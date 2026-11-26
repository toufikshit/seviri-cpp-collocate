"""Native MSG/SEVIRI geostationary grid, built from each file's own metadata (never hard-coded).

Conventions (checked on every file, error otherwise):

* CF ``grid_mapping_name = geostationary`` with ``sweep_angle_axis = y`` (the CGMS/Meteosat convention);
* ``x``/``y`` are scanning angles in radians, uniformly spaced; their sign/orientation is read from the axes
  (CLAAS-3: x increases with column = eastward, y decreases with row = row 0 is north);
* pixel centres are the axis values; a location belongs to the pixel whose centre angle is nearest on both axes;
* the ellipsoid is the file's ``semi_major_axis``/``semi_minor_axis`` (CGMS: 6378169 / 6356583.8 m) and the
  satellite sits at ``perspective_point_height`` above the equator at ``longitude_of_projection_origin``.

The forward model works for points *above* the ellipsoid (cloud tops), which the parallax module needs:
for an ECEF point P (rotated so that the satellite meridian is x), with satellite distance Rs = a + h,

    x = atan( Py / (Rs - Px) ),     y = atan( Pz / hypot(Py, Rs - Px) )

which is exactly PROJ ``+proj=geos +sweep=y`` for surface points (tests check against pyproj).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class GeosGrid:
    a: float
    b: float
    h: float
    lon0: float
    x: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)
    sweep: str = "y"

    # ------------------------------------------------------------------------------------------- construction
    @classmethod
    def from_attrs(cls, proj_attrs: dict, x: np.ndarray, y: np.ndarray) -> "GeosGrid":
        gm = str(proj_attrs.get("grid_mapping_name", ""))
        if gm != "geostationary":
            raise ValueError(f"grid_mapping_name {gm!r} is not 'geostationary'")
        sweep = str(proj_attrs.get("sweep_angle_axis", ""))
        if sweep != "y":
            raise ValueError(f"sweep_angle_axis {sweep!r} is not supported (only 'y', the MSG convention)")
        lat0 = float(proj_attrs.get("latitude_of_projection_origin", 0.0))
        if lat0 != 0.0:
            raise ValueError("latitude_of_projection_origin must be 0")
        g = cls(a=float(proj_attrs["semi_major_axis"]), b=float(proj_attrs["semi_minor_axis"]),
                h=float(proj_attrs["perspective_point_height"]), lon0=float(proj_attrs["longitude_of_projection_origin"]),
                x=np.asarray(x, dtype=float), y=np.asarray(y, dtype=float), sweep=sweep)
        g._check_axes()
        return g

    def _check_axes(self):
        for name, ax in (("x", self.x), ("y", self.y)):
            if ax.ndim != 1 or ax.size < 2:
                raise ValueError(f"{name} axis must be 1-D")
            d = np.diff(ax)
            if not (np.all(d > 0) or np.all(d < 0)):
                raise ValueError(f"{name} axis is not strictly monotonic")
            if np.max(np.abs(d - d.mean())) > 1e-6 * abs(d.mean()):
                raise ValueError(f"{name} axis is not uniformly spaced")
            if np.max(np.abs(ax)) > 0.2:
                raise ValueError(f"{name} axis does not look like scanning angles in radians")

    # ------------------------------------------------------------------------------------------- properties
    @property
    def shape(self) -> tuple[int, int]:
        return (self.y.size, self.x.size)

    @property
    def dx(self) -> float:
        return float((self.x[-1] - self.x[0]) / (self.x.size - 1))

    @property
    def dy(self) -> float:
        return float((self.y[-1] - self.y[0]) / (self.y.size - 1))

    @property
    def signature(self) -> str:
        """Hash of everything that determines navigation; equal signatures share cached pixel lookups."""
        h = hashlib.sha1()
        h.update(np.array([self.a, self.b, self.h, self.lon0]).tobytes())
        h.update(self.x.tobytes())
        h.update(self.y.tobytes())
        return h.hexdigest()[:16]

    @property
    def proj4(self) -> str:
        return f"+proj=geos +a={self.a} +b={self.b} +h={self.h} +lon_0={self.lon0} +sweep={self.sweep} +units=m +no_defs"

    # ------------------------------------------------------------------------------------------- ellipsoid
    def geodetic_to_ecef(self, lat, lon, alt=0.0):
        """ECEF (m) on the grid ellipsoid; ``lon`` relative to Greenwich."""
        lat = np.radians(np.asarray(lat, dtype=float))
        lon = np.radians(np.asarray(lon, dtype=float))
        alt = np.asarray(alt, dtype=float)
        e2 = 1.0 - (self.b / self.a) ** 2
        n = self.a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        X = (n + alt) * np.cos(lat) * np.cos(lon)
        Y = (n + alt) * np.cos(lat) * np.sin(lon)
        Z = (n * (1.0 - e2) + alt) * np.sin(lat)
        return X, Y, Z

    def ecef_to_geodetic(self, X, Y, Z):
        """(lat, lon, alt) from ECEF with Bowring's method + 3 Newton refinements (sub-mm for |alt| < 100 km)."""
        X, Y, Z = (np.asarray(v, dtype=float) for v in (X, Y, Z))
        a, b = self.a, self.b
        e2 = 1.0 - (b / a) ** 2
        ep2 = (a / b) ** 2 - 1.0
        p = np.hypot(X, Y)
        th = np.arctan2(Z * a, p * b)
        lat = np.arctan2(Z + ep2 * b * np.sin(th) ** 3, p - e2 * a * np.cos(th) ** 3)
        for _ in range(3):
            n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
            alt = p / np.cos(lat) - n
            lat = np.arctan2(Z, p * (1.0 - e2 * n / (n + alt)))
        n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        alt = p / np.cos(lat) - n
        return np.degrees(lat), np.degrees(np.arctan2(Y, X)), alt

    def satellite_ecef(self, sub_lon: float | None = None, sub_lat: float = 0.0, alt: float | None = None):
        """Satellite ECEF. Default: nominal position (lon0, 0, h). Pass the file's actual sub-satellite point for
        parallax (``subsatellite_lon/lat/alt``; ``alt`` is the height above the ellipsoid in metres)."""
        lon = self.lon0 if sub_lon is None else sub_lon
        return self.geodetic_to_ecef(sub_lat, lon, self.h if alt is None else alt)

    # ------------------------------------------------------------------------------------------- forward / inverse
    def ecef_to_angles(self, X, Y, Z):
        """Scanning angles (x, y) in radians of ECEF points seen from the NOMINAL satellite position."""
        lam = np.radians(self.lon0)
        Px = X * np.cos(lam) + Y * np.sin(lam)
        Py = -X * np.sin(lam) + Y * np.cos(lam)
        Rs = self.a + self.h
        tmp = Rs - Px
        return np.arctan(Py / tmp), np.arctan(Z / np.hypot(Py, tmp))

    def forward(self, lat, lon, alt=0.0):
        """(x, y, visible): scanning angles of geodetic points (alt in m above the ellipsoid).

        ``visible`` is False when the Earth hides the point from the nominal satellite position.
        """
        X, Y, Z = self.geodetic_to_ecef(lat, lon, alt)
        x, y = self.ecef_to_angles(X, Y, Z)
        S = self.satellite_ecef()
        vis = self._ray_visible(S, (X, Y, Z))
        return x, y, vis

    def _ray_visible(self, S, P):
        """True where the segment S->P does not enter the ellipsoid before P (P itself may be on the surface)."""
        d = [p - s for p, s in zip(P, S)]
        a2, b2 = self.a ** 2, self.b ** 2
        A = (d[0] ** 2 + d[1] ** 2) / a2 + d[2] ** 2 / b2
        B = 2.0 * ((S[0] * d[0] + S[1] * d[1]) / a2 + S[2] * d[2] / b2)
        C = (S[0] ** 2 + S[1] ** 2) / a2 + S[2] ** 2 / b2 - 1.0
        disc = B * B - 4.0 * A * C
        with np.errstate(invalid="ignore", divide="ignore"):
            t1 = 2.0 * C / (-B + np.sqrt(np.where(disc > 0, disc, 0.0)))  # first (near) intersection
        return np.where(disc <= 0, True, t1 >= 1.0 - 1e-7)

    def inverse(self, x, y):
        """(lat, lon) of the ellipsoid point seen at scanning angles (x, y); NaN off the disk (PROJ algorithm)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        rg = (self.a + self.h) / self.a
        rp = self.b / self.a
        Vx = -1.0
        Vy = np.tan(x)
        Vz = np.tan(y) * np.hypot(1.0, Vy)
        A = Vy * Vy + (Vz / rp) ** 2 + Vx * Vx
        B = 2.0 * rg * Vx
        det = B * B - 4.0 * A * (rg * rg - 1.0)
        with np.errstate(invalid="ignore"):
            k = (-B - np.sqrt(det)) / (2.0 * A)
        Vx2 = rg + k * Vx
        Vy2 = Vy * k
        Vz2 = Vz * k
        lam = np.arctan2(Vy2, Vx2)
        phi = np.arctan(Vz2 * np.cos(lam) / Vx2)
        phi = np.arctan(np.tan(phi) / rp ** 2)
        lat = np.degrees(phi)
        lon = np.degrees(lam) + self.lon0
        lon = (lon + 180.0) % 360.0 - 180.0
        bad = ~(det >= 0)
        return np.where(bad, np.nan, lat), np.where(bad, np.nan, lon)

    # ------------------------------------------------------------------------------------------- pixel lookup
    def fractional_index(self, x, y):
        """Fractional (row, col) of scanning angles; integer values are pixel centres."""
        col = (np.asarray(x, dtype=float) - self.x[0]) / self.dx
        row = (np.asarray(y, dtype=float) - self.y[0]) / self.dy
        return row, col

    def angles_to_pixel(self, x, y):
        """Nearest pixel (row, col, inside): ``inside`` False outside the stored grid or for NaN input."""
        rowf, colf = self.fractional_index(x, y)
        ok = np.isfinite(rowf) & np.isfinite(colf)
        row = np.rint(np.where(ok, rowf, -1)).astype(np.int64)
        col = np.rint(np.where(ok, colf, -1)).astype(np.int64)
        inside = ok & (row >= 0) & (row < self.y.size) & (col >= 0) & (col < self.x.size)
        return np.where(inside, row, -1), np.where(inside, col, -1), inside

    def latlon_to_pixel(self, lat, lon, alt=0.0):
        """Vectorised nearest native pixel of geodetic points: (row, col, valid).

        ``valid`` requires the point to be visible, inside the grid and the pixel centre to be on the Earth disk.
        """
        x, y, vis = self.forward(lat, lon, alt)
        row, col, inside = self.angles_to_pixel(x, y)
        clat, _ = self.pixel_center(np.where(inside, row, 0), np.where(inside, col, 0))
        valid = vis & inside & np.isfinite(clat)
        return np.where(valid, row, -1), np.where(valid, col, -1), valid

    def pixel_center(self, row, col):
        """(lat, lon) of pixel centres on the ellipsoid; NaN off the disk."""
        row = np.asarray(row)
        col = np.asarray(col)
        return self.inverse(self.x[col], self.y[row])

    def pixel_size_km(self, row, col):
        """Local centre-to-centre spacing (km) along columns (E-W) and rows (N-S) at given pixels."""
        from pyproj import Geod
        g = Geod(a=self.a, b=self.b)
        row = np.clip(np.asarray(row), 1, self.y.size - 2)
        col = np.clip(np.asarray(col), 1, self.x.size - 2)
        la0, lo0 = self.pixel_center(row, col)
        la1, lo1 = self.pixel_center(row, col + 1)
        la2, lo2 = self.pixel_center(row + 1, col)
        _, _, dc = g.inv(lo0, la0, lo1, la1)
        _, _, dr = g.inv(lo0, la0, lo2, la2)
        return np.asarray(dc) / 1e3, np.asarray(dr) / 1e3

    def viewing_geometry(self, lat, lon, alt=0.0, sat=None):
        """Satellite zenith and azimuth angles (deg) at geodetic points; ``sat`` = ECEF tuple (default nominal)."""
        S = self.satellite_ecef() if sat is None else sat
        X, Y, Z = self.geodetic_to_ecef(lat, lon, alt)
        la = np.radians(np.asarray(lat, dtype=float))
        lo = np.radians(np.asarray(lon, dtype=float))
        d = [s - p for s, p in zip(S, (X, Y, Z))]
        e = (-np.sin(lo), np.cos(lo), 0.0 * lo)
        n = (-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la))
        u = (np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la))
        de = sum(a * b for a, b in zip(d, e))
        dn = sum(a * b for a, b in zip(d, n))
        du = sum(a * b for a, b in zip(d, u))
        vza = np.degrees(np.arctan2(np.hypot(de, dn), du))
        vaz = np.degrees(np.arctan2(de, dn)) % 360.0
        return vza, vaz
