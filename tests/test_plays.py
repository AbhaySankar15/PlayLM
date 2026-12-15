from playlm.data.plays import BANNED_COLUMNS, build_events_from_frame


def test_only_sea_offense_scrimmage_events(raw_small):
    ev = build_events_from_frame(raw_small)
    # false start, fake punt and opponent play are dropped
    assert ev.height == 8
    assert set(ev["call"].to_list()) == {"pass", "run", "kneel", "spike"}


def test_events_are_in_game_order(raw_small):
    ev = build_events_from_frame(raw_small)
    assert ev["play_id"].to_list() == sorted(ev["play_id"].to_list())
    assert ev["event_index"].to_list() == list(range(ev.height))


def test_label_definition(raw_small):
    ev = build_events_from_frame(raw_small).to_pandas().set_index("play_id")
    assert ev.loc[20, "call"] == "pass"  # scramble counts as a pass call
    assert ev.loc[40, "call"] == "pass" and ev.loc[40, "is_target"]  # penalty, call known
    assert not ev.loc[80, "is_target"]  # two-point attempt
    assert not ev.loc[90, "is_target"]  # aborted snap
    assert not ev.loc[60, "is_target"] and not ev.loc[70, "is_target"]
    assert ev["is_target"].sum() == 4


def test_banned_columns_not_exported(raw_small):
    ev = build_events_from_frame(raw_small)
    assert not set(BANNED_COLUMNS) & set(ev.columns)


def test_coach_is_seahawks_coach(raw_small):
    ev = build_events_from_frame(raw_small)
    assert set(ev["coach"].to_list()) == {"Pete Carroll"}


def test_timeout_charged_on_snap_row_is_restored_to_presnap_value():
    from conftest import make_raw

    raw = make_raw(
        [
            {
                "play_type": "pass",
                "pass": 1.0,
                "timeout": 1.0,
                "timeout_team": "ATL",
                "posteam_timeouts_remaining": 3.0,
                "defteam_timeouts_remaining": 1.0,
            },
            {
                "play_type": "run",
                "rush": 1.0,
                "timeout": 1.0,
                "timeout_team": "SEA",
                "posteam_timeouts_remaining": 2.0,
                "defteam_timeouts_remaining": 1.0,
            },
            {
                "play_type": "run",
                "rush": 1.0,
                "posteam_timeouts_remaining": 2.0,
                "defteam_timeouts_remaining": 1.0,
            },
        ]
    )
    ev = build_events_from_frame(raw)
    assert ev["defteam_timeouts_remaining"].to_list() == [2.0, 1.0, 1.0]
    assert ev["posteam_timeouts_remaining"].to_list() == [3.0, 3.0, 2.0]
