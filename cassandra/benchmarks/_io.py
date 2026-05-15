"""Caching downloader for benchmark datasets.

Stores fetched files under ``~/.cache/cassandra/`` (or
``$CASSANDRA_CACHE_DIR`` if set). On subsequent calls returns the
cached path. Network failures are returned as None (so loaders can
fall back / skip cleanly).
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import time
import urllib.error
import urllib.request


_UA = "cassandra-transitions/0.1 (research)"


def cache_dir() -> pathlib.Path:
    """Cache directory; created if missing."""
    base = os.environ.get("CASSANDRA_CACHE_DIR")
    if base:
        p = pathlib.Path(base)
    else:
        p = pathlib.Path.home() / ".cache" / "cassandra"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _cached_path(url: str, suffix: str | None = None) -> pathlib.Path:
    """Deterministic cache path for a URL."""
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    if suffix is None:
        suffix = pathlib.Path(url.split("?", 1)[0]).suffix or ".bin"
    return cache_dir() / f"{h}{suffix}"


def fetch_cached(url: str, suffix: str | None = None,
                 timeout: float = 60.0,
                 force: bool = False) -> pathlib.Path | None:
    """Return the cached path for `url`, downloading if missing.

    Returns None if the download fails on a fresh cache miss.
    Cached files survive across runs.
    """
    target = _cached_path(url, suffix=suffix)
    if target.exists() and not force:
        return target
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA, "Accept": "*/*",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    return target


def is_offline_only() -> bool:
    """If True (env var CASSANDRA_OFFLINE=1), refuse to fetch missing
    files even if cache is empty. Tests use this to stay deterministic."""
    return bool(int(os.environ.get("CASSANDRA_OFFLINE", "0") or "0"))
