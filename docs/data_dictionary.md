# Data dictionary & data notes

Generated numbers live in [reports/data_profile.md](../reports/data_profile.md). This file
holds the *definitions* and the findings that need human judgement.

## Sources
| Dataset | Client call | Seasons | Stored | Status |
|---|---|---|---|---|
| nflverse play-by-play | `nflreadpy.load_pbp` | 1999–2026 (2026 partial, 13 games as of 2026-12-15) | `data/raw/pbp/pbp_{season}.parquet` + JSON provenance | **in use** |
| nflverse participation (NGS) | `nflreadpy.load_participation` | 2016–2025 (client rejects 2026) | not stored | candidate (M5) |
| FTN charting | `nflreadpy.load_ftn_charting` | 2022–2026 | not stored | candidate (M5) |

Participation columns, sorted by when they're known:
- **Pre-snap (usable):** `offense_formation`, `offense_personnel`, `defense_personnel`, `defenders_in_box`.
- **Post-snap (leakage; never use as features):** `route`, `time_to_throw`, `was_pressure`, `number_of_pass_rushers`, `defense_coverage_type`, `defense_man_zone_type`, `ngs_air_yards`.

FTN columns, sorted the same way:
- **Pre-snap:** `starting_hash`, `qb_location`, `n_offense_backfield`, `n_defense_box`, `is_no_huddle`.
- **Ambiguous:** `is_motion`. It covers pre-snap motion and motion at the snap, so it needs care.
- **Targets / play descriptors:** `is_play_action`, `is_screen_pass`, `is_rpo`, `is_trick_play`, `is_qb_sneak`.
- **Post-snap:** everything else.

## Events table: `data/interim/sea_offense_events.parquet`
Built by `playlm.data.plays.build_events_from_frame`. It holds one row per SEA offensive
scrimmage snap with an identifiable call (`play_type` ∈ pass, run, no_play, qb_kneel,
qb_spike), ordered by `(game_id, play_id)`. `event_index` is the 0-based position within the game.

### Run/pass label (`call`, `is_target`). Provisional, see DECISIONS D6
- `call = pass` when nflverse `pass == 1`. This includes sacks, **QB scrambles** (a pass
  call that broke down) and penalty no-plays whose description shows a pass.
- `call = run` when `rush == 1`, meaning designed runs, including penalty no-plays with a run.
- `call = kneel` / `spike` for `qb_kneel` / `qb_spike` plays. These are events but not targets.
- **Dropped entirely:**
  - pre-snap penalties with no identifiable call (e.g. false starts);
  - special-teams plays, including fake punts and fake field goals;
  - timeouts and end-of-quarter rows.
- `is_target = call ∈ {pass, run} & not two-point & not aborted snap & down not null`.
  - Aborted snaps (fumbled exchanges) are kept as events but excluded as targets, because nflverse often codes them as runs whatever the call was.
- **Caveat:** RPOs and some designed QB runs are hard to label as run or pass. We trust the nflverse coding.

### Column groups (defined in `plays.py`)
- `PRESNAP_COLUMNS`: game state and pre-game context. **Usable for the play itself.**
- `ALIGNMENT_COLUMNS` (`shotgun`, `no_huddle`): observable before the snap, but chosen by the offense. Used only in **Tier B**.
- `OUTCOME_COLUMNS`: describe the play or its result. **Only usable for later plays.**
- `BANNED_COLUMNS`: final scores (`result`, `total`, `home_score`, `away_score`), future-of-drive fields (`drive_play_count`, `fixed_drive_result`, `series_result`...), and model outputs (`xpass`, `pass_oe`, `ep`/`epa`/`wp`/`wpa`/`success`/`cp`/`cpoe`). These are never exported.
  - The EP/WP models were trained on multi-season league data, so we use raw outcomes (yards, first downs, turnovers) instead.

## Known data issues
1. **Shotgun and no-huddle are not usable before about 2009.** They are never null, but are coded 0. Shotgun rate is ≈0–7% for 1999–2008 and then jumps to 40% in 2009. This looks like a charting change, not a real change in tactics, so these flags need era-aware handling. `pass_location`, `pass_length` and `air_yards` are **absent 1999–2005**.
   - The ≈80–88% coverage from 2006 on is expected: sacks and scramble-type plays have no pass target.
2. `run_gap` is null for runs up the middle by design, so it has ~60–80% coverage. `run_location` coverage is ~95%.
3. `order_sequence` is null for 1999–2000, so events are ordered by `play_id`. There are 45 clock increases within quarters across 31k events:
   - 31 are overtime resets (expected);
   - 14 are clock-recording errors or out-of-order rows in the source (e.g. `2001_09_OAK_SEA` play 587). For those plays, "previous play" features come from a later play. None are in the test seasons; we accept this as source noise.
4. Weather (`temp`, `wind`) is often missing (21–94% coverage). It's null for domes, and inconsistent in 2022 and 2026.
5. 2026 is a partial season, and the data will change as nflverse updates. Reproducibility requires the provenance JSON (sha256).
6. Postseason plays are included and flagged by `season_type == "POST"`.
7. **Timeouts on snap rows:** when a timeout or challenge is charged on the same row as a snap, nflverse shows the timeout counts *after* the charge. `plays.py` adds the charged timeout back to restore the pre-snap value (92 SEA rows 1999–2025).

## Regimes (data-derived from `home_coach`/`away_coach` and the top passer)
| Head coach | Seasons | Primary QB by season (data) |
|---|---|---|
| Mike Holmgren | 1999–2008 | Kitna, then Hasselbeck (Wallace in 2008) |
| Jim Mora | 2009 | Hasselbeck |
| Pete Carroll | 2010–2023 | Hasselbeck (2010), T. Jackson (2011), R. Wilson (2012–21), G. Smith (2022–23) |
| Mike Macdonald | 2024–2026 | G. Smith (2024), S. Darnold (2025–26) |

Offensive coordinators are not in nflverse data. If OC is needed (e.g. 2024 vs 2025 is a
sharp style change: pass rate 0.67 → 0.53, shotgun 0.78 → 0.47), add a small curated
table with cited sources. It must be verified before use.
