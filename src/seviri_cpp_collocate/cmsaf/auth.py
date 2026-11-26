"""Credentials for the CM SAF order server.

Sources, in order of precedence (the first that is complete wins):

1. explicit ``user`` / ``password`` arguments (e.g. from ``getpass``) - never stored;
2. environment variables ``CMSAF_USER`` / ``CMSAF_PASSWORD`` (``CMSAF_ORDER_USER`` / ``CMSAF_ORDER_PASSWORD`` accepted);
3. a netrc file (``NETRC`` env var, ``~/.netrc`` or ``%USERPROFILE%\\_netrc``) with a ``machine cmsaf.dwd.de`` entry,
   which ``requests`` reads by itself.

Credentials are never printed, logged, written to manifests or embedded in URLs by this package.
"""
from __future__ import annotations

import netrc
import os
from pathlib import Path

CMSAF_HOST = "cmsaf.dwd.de"
USER_AGENT = "seviri-cpp-collocate"


def _netrc_path() -> Path | None:
    if os.environ.get("NETRC"):
        p = Path(os.environ["NETRC"])
        return p if p.exists() else None
    home = Path.home()
    for name in (".netrc", "_netrc"):
        if (home / name).exists():
            return home / name
    return None


def credential_source(user: str | None = None, password: str | None = None, host: str = CMSAF_HOST) -> str:
    """Describe (without revealing) where credentials will come from: 'arguments', 'environment', 'netrc' or 'none'."""
    if user and password:
        return "arguments"
    if (os.environ.get("CMSAF_USER") and os.environ.get("CMSAF_PASSWORD")) or (
            os.environ.get("CMSAF_ORDER_USER") and os.environ.get("CMSAF_ORDER_PASSWORD")):
        return "environment"
    p = _netrc_path()
    if p is not None:
        try:
            if netrc.netrc(str(p)).authenticators(host):
                return "netrc"
        except (netrc.NetrcParseError, OSError):
            return "none"
    return "none"


def make_session(user: str | None = None, password: str | None = None, pool: int = 16):
    """A ``requests.Session`` authenticated from the first available source (see module docstring)."""
    import requests
    from requests.adapters import HTTPAdapter

    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool)
    s.mount("https://", ad)
    s.mount("http://", ad)
    if user and password:
        s.auth = (user, password)
    elif os.environ.get("CMSAF_USER") and os.environ.get("CMSAF_PASSWORD"):
        s.auth = (os.environ["CMSAF_USER"], os.environ["CMSAF_PASSWORD"])
    elif os.environ.get("CMSAF_ORDER_USER") and os.environ.get("CMSAF_ORDER_PASSWORD"):
        s.auth = (os.environ["CMSAF_ORDER_USER"], os.environ["CMSAF_ORDER_PASSWORD"])
    # otherwise requests falls back to netrc on its own (trust_env=True)
    return s
