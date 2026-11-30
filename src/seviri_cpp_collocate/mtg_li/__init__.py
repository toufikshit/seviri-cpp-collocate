"""MTG Lightning Imager (LI) Level-2 at point sites, merged with 1-min disdrometer DSD.

Recommended product: **LI-2-LFL (Lightning Flashes, EO:EUM:DAT:0691)**. It is one record per flash with a
millisecond time, position, radiance, duration, footprint, group/event counts and the L2 filter confidence. That gives
exact 1-min bins and counts within any radius of a site, from the smallest files of all LI products
(about 300 KB per 10 min). The accumulated products (AF/AFA/AFR) are 30-s, 2-km grids derived from the same flashes;
the group/event products (LGR/LEF) are 5-12x larger and finer than DSD needs.

Typical use::

    from seviri_cpp_collocate import mtg_li
    tok = mtg_li.token()                                   # EUMETSAT key/secret from env or ~/.eumdac/credentials
    files = mtg_li.download_days(tok, ["2025-07-15"], "li_raw")
    feats = mtg_li.day_features(files, sites, "2025-07-15")   # xr.Dataset (site, time) at 1 min
    merged = mtg_li.merge_station(l2e_1min, feats.sel(site="X"))
"""
from .access import COLLECTIONS, LI_START, credentials, download_days, search, token
from .lfl import read_lfl
from .features import DEFAULT_RADII_KM, day_features, haversine_km
from .merge import merge_station, to_flat_table

__all__ = ["COLLECTIONS", "LI_START", "credentials", "token", "search", "download_days", "read_lfl",
           "DEFAULT_RADII_KM", "day_features", "haversine_km", "merge_station", "to_flat_table"]
