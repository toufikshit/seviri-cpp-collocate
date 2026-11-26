"""Command line: ``cmsaf-cpp download | extract | plot | inspect | validate``."""
from __future__ import annotations

import argparse
import getpass
import json
import sys


def _p_download(sub):
    p = sub.add_parser("download", help="inventory and fetch the scenes of a CM SAF order")
    p.add_argument("order_id", help="e.g. ORD73004")
    p.add_argument("dest", help="destination folder (scenes/, inventory/, tars/)")
    p.add_argument("--start", help="first nominal time or date (inclusive)")
    p.add_argument("--end", help="last nominal time or date (a date includes the whole day)")
    p.add_argument("--mode", choices=["auto", "members", "tar"], default="auto")
    p.add_argument("--workers", type=int, default=8, help="parallel connections (default 8)")
    p.add_argument("--inventory-only", action="store_true", help="only list TARs and members")
    p.add_argument("--max-gib", type=float, default=5.0, help="stop if the transfer exceeds this (default 5)")
    p.add_argument("--yes-large", action="store_true", help="allow transfers above --max-gib")
    p.add_argument("--md5-file", help="official '<md5>  <tar>' list, if the order notification provides one")
    p.add_argument("--user", help="CM SAF user (else CMSAF_USER or netrc)")
    p.add_argument("--ask-password", action="store_true", help="prompt for the password (not echoed)")


def _p_extract(sub):
    p = sub.add_parser("extract", help="collocate scenes with points and/or CML paths")
    p.add_argument("scenes", help="folder or glob of CPP NetCDF scenes")
    p.add_argument("out_dir")
    p.add_argument("--points", help="CSV: site_id,latitude,longitude[,altitude_m]")
    p.add_argument("--cmls", help="CSV: link_id,latitude_a,longitude_a,latitude_b,longitude_b[,...]")
    p.add_argument("--parallax", choices=["none", "cth", "sensitivity"], default="none")
    p.add_argument("--cth-dir", help="folder with CM SAF cloud-top (CTX) files for --parallax cth")
    p.add_argument("--variables", default="cph_ext,cph,cot,cwp,cre,cdnc,cgt,processing_flag")
    p.add_argument("--neighbourhood", action="store_true", help="3x3 neighbourhood sensitivity")
    p.add_argument("--profile", action="store_true", help="per-pixel CML path profiles (parquet)")
    p.add_argument("--workers", default="auto", help="'auto' (CPU count and memory) or an integer")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--interval-minutes", type=int, default=15)


def _p_plot(sub):
    p = sub.add_parser("plot", help="map a result over a scene")
    p.add_argument("result", help="points.nc or cmls.nc")
    p.add_argument("out", help="output image (png/pdf)")
    p.add_argument("--scene", help="CPP scene drawn underneath (cph_ext pixels)")
    p.add_argument("--time", help="time step to draw (nearest)")
    p.add_argument("--cth-dir", help="draw CTH contours from CTX files")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cmsaf-cpp", description="CM SAF SEVIRI CPP collocation at points and CMLs")
    ap.add_argument("--version", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    _p_download(sub)
    _p_extract(sub)
    _p_plot(sub)
    p = sub.add_parser("inspect", help="audit the variables of one scene")
    p.add_argument("scene")
    p = sub.add_parser("validate", help="navigation / class checks on one scene")
    p.add_argument("scene")
    p.add_argument("--aux", help="CM SAF CLAAS-3 aux file (claas3_level2_aux_data.nc)")
    a = ap.parse_args(argv)
    if a.version:
        from . import __version__
        print(__version__)
        return 0
    from . import api
    if a.cmd == "download":
        pw = getpass.getpass("CM SAF password: ") if a.ask_password else None
        man = api.download(a.order_id, a.dest, a.start, a.end, user=a.user, password=pw, mode=a.mode,
                           workers=a.workers, max_bytes=a.max_gib * 2 ** 30, confirm_large=a.yes_large,
                           inventory_only=a.inventory_only, md5_file=a.md5_file)
        print(f"{len(man)} scene(s) in the inventory" if a.inventory_only else f"{len(man)} verified scene file(s)")
    elif a.cmd == "extract":
        w = a.workers if a.workers == "auto" else int(a.workers)
        s = api.extract(a.scenes, a.out_dir, points=a.points, cmls=a.cmls, parallax=a.parallax, cth_dir=a.cth_dir,
                        variables=tuple(a.variables.split(",")), neighbourhood=a.neighbourhood, profile=a.profile,
                        workers=w, resume=not a.no_resume, interval_minutes=a.interval_minutes)
        print(json.dumps({k: s[k] for k in s if k not in ("workers",)}, indent=1, default=str))
    elif a.cmd == "plot":
        print(api.plot(a.result, scene=a.scene, out=a.out, time=a.time, cth_dir=a.cth_dir))
    elif a.cmd == "inspect":
        print(json.dumps(api.inspect(a.scene), indent=1, default=str))
    elif a.cmd == "validate":
        print(json.dumps(api.validate(a.scene, a.aux), indent=1, default=str))
    else:
        ap.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
