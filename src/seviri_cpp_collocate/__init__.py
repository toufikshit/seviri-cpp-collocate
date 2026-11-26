"""seviri-cpp-collocate: CM SAF SEVIRI CPP cloud properties at point sites and along microwave links.

Three functions cover the workflow::

    import seviri_cpp_collocate as scc
    scc.download("ORD73004", "data", start="2022-01-12", end="2022-01-12")       # credentials from env/netrc
    scc.extract("data/scenes", "out", points="sites.csv", cmls="links.csv")       # -> out/points.nc, out/cmls.nc
    scc.plot("out/points.nc", scene="data/scenes/CPPin...nc", out="map.png")
"""
from ._version import __version__
from .api import download, extract, inspect, plot, validate
from .output.tables import to_table

__all__ = ["__version__", "download", "extract", "plot", "inspect", "validate", "to_table"]
