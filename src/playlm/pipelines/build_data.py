"""Pipeline: download raw play-by-play (cached) and build the SEA events table.

Usage:
    uv run python -m playlm.pipelines.build_data [--first 1999] [--last 2026] [--force]
"""

from __future__ import annotations

import argparse

from playlm.config import FIRST_SEASON, INTERIM_DIR
from playlm.data.acquire import download_pbp
from playlm.data.plays import build_events, events_path

DEFAULT_LAST = 2026  # include the in-progress season; splits decide how it is used


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, default=FIRST_SEASON)
    p.add_argument("--last", type=int, default=DEFAULT_LAST)
    p.add_argument("--force", action="store_true", help="re-download raw seasons")
    args = p.parse_args(argv)

    seasons = list(range(args.first, args.last + 1))
    download_pbp(seasons, force=args.force)
    events = build_events(seasons)
    out = events_path()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    events.write_parquet(out)
    n_target = int(events["is_target"].sum())
    print(
        f"wrote {out} ({events.height} events, {n_target} run/pass targets, "
        f"seasons {args.first}-{args.last})"
    )


if __name__ == "__main__":
    main()
