import json

import polars as pl
import pytest

from playlm.data.acquire import download_pbp_season, raw_pbp_path


def _fake_loader(season: int) -> pl.DataFrame:
    return pl.DataFrame({"season": [season, season], "play_id": [1.0, 2.0]})


def test_download_writes_parquet_and_metadata(tmp_path):
    path = download_pbp_season(2020, tmp_path, loader=_fake_loader)
    assert path == raw_pbp_path(2020, tmp_path)
    assert pl.read_parquet(path).height == 2
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["season"] == 2020 and meta["rows"] == 2 and len(meta["sha256"]) == 64


def test_download_is_idempotent(tmp_path):
    calls = []

    def loader(season):
        calls.append(season)
        return _fake_loader(season)

    download_pbp_season(2020, tmp_path, loader=loader)
    download_pbp_season(2020, tmp_path, loader=loader)
    assert calls == [2020]
    download_pbp_season(2020, tmp_path, loader=loader, force=True)
    assert calls == [2020, 2020]


def test_download_rejects_wrong_season(tmp_path):
    with pytest.raises(ValueError, match="Expected only season"):
        download_pbp_season(2021, tmp_path, loader=_fake_loader_wrong)


def test_download_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="no rows"):
        download_pbp_season(2020, tmp_path, loader=lambda s: pl.DataFrame({"season": []}))


def _fake_loader_wrong(season: int) -> pl.DataFrame:
    return _fake_loader(season - 1)
