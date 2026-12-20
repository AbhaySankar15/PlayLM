"""Download and cache raw nflverse play-by-play data.

Raw files are full-league seasons, stored unmodified as parquet with a JSON sidecar
recording provenance (source, client version, download time, row count, checksum).
Raw data is treated as immutable: an existing file is never overwritten unless
``force=True``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import polars as pl

from playlm.config import RAW_DIR

Loader = Callable[[int], pl.DataFrame]


def _default_loader(season: int) -> pl.DataFrame:
    import nflreadpy

    return nflreadpy.load_pbp(season)


def raw_pbp_path(season: int, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / "pbp" / f"pbp_{season}.parquet"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_pbp_season(
    season: int,
    raw_dir: Path = RAW_DIR,
    *,
    force: bool = False,
    loader: Loader = _default_loader,
) -> Path:
    """Download one season of league-wide play-by-play to ``raw_dir``; return its path.

    Idempotent: if the file already exists and ``force`` is False, nothing is downloaded.
    """
    path = raw_pbp_path(season, raw_dir)
    if path.exists() and not force:
        return path
    _write_season(loader(season), season, path)
    return path


def snapshot_path(season: int, stamp: str, raw_dir: Path = RAW_DIR) -> Path:
    return raw_dir / "pbp" / "snapshots" / f"pbp_{season}_{stamp}.parquet"


def snapshot_pbp_season(
    season: int,
    stamp: str | None = None,
    raw_dir: Path = RAW_DIR,
    *,
    loader: Loader = _default_loader,
) -> Path:
    """Download a dated snapshot of an in-progress season (D21).

    The canonical ``pbp_<season>.parquet`` is never overwritten, so earlier results stay
    reproducible; each refresh becomes ``snapshots/pbp_<season>_<YYYY-MM-DD>.parquet``.
    An existing snapshot for the same stamp is reused, never replaced.
    """
    stamp = stamp or datetime.now(UTC).date().isoformat()
    path = snapshot_path(season, stamp, raw_dir)
    if path.exists():
        return path
    _write_season(loader(season), season, path)
    return path


def _write_season(df: pl.DataFrame, season: int, path: Path) -> None:
    if df.height == 0:
        raise ValueError(f"Loader returned no rows for season {season}")
    seasons_present = set(df["season"].unique().to_list())
    if seasons_present != {season}:
        raise ValueError(f"Expected only season {season}, got {sorted(seasons_present)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)  # atomic: never leave a half-written raw file
    meta = {
        "source": "nflverse play-by-play via nflreadpy.load_pbp",
        "season": season,
        "nflreadpy_version": _safe_version("nflreadpy"),
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": df.height,
        "columns": df.width,
        "sha256": _sha256(path),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def download_pbp(
    seasons: Iterable[int],
    raw_dir: Path = RAW_DIR,
    *,
    force: bool = False,
    loader: Loader = _default_loader,
) -> list[Path]:
    return [download_pbp_season(s, raw_dir, force=force, loader=loader) for s in seasons]


def _safe_version(pkg: str) -> str | None:
    try:
        return version(pkg)
    except Exception:
        return None
