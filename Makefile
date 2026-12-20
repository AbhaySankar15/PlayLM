# Reproduce everything from scratch: `make all` (downloads ~373 MB of nflverse data once).
UV ?= uv
PY = $(UV) run python -m

.PHONY: all setup check data profile m2 m3 x1 reports rolling errors m4 regime showcase league

all: setup check data profile m2 m3 x1 reports rolling errors m4 regime league showcase

setup:
	$(UV) sync

check:
	$(UV) run ruff check . && $(UV) run ruff format --check . && $(UV) run pytest -q

data:
	$(PY) playlm.pipelines.build_data

profile:
	$(PY) playlm.pipelines.data_report

m2:
	$(PY) playlm.pipelines.run_experiments experiments/configs/m2/*.toml --final

m3:
	$(PY) playlm.pipelines.run_experiments experiments/configs/m3/*.toml --final

x1:
	$(PY) playlm.pipelines.run_experiments experiments/configs/x1/*.toml --final

reports:
	$(PY) playlm.pipelines.benchmark_report --prefix m2 --highlight m2_logreg_spline_A m2_logreg_spline_B2009 m2_lookup_dd
	$(PY) playlm.pipelines.benchmark_report --prefix m3 --highlight m3_gbm_B_full_mask1999 m3_gbm_A_full m3_logreg_spline_A_full --reference m3_gbm_A_full m3_gbm_B_full_mask1999
	$(PY) playlm.pipelines.benchmark_report --prefix x1 --highlight x1_ngram_situation_drive_o3 x1_ngram_driveoutcome_o4 x1_ngram_game_o5 --reference x1_ngram_situation_o1 x1_ngram_drive_o7
	$(PY) playlm.pipelines.m3_figures

rolling:
	$(PY) playlm.pipelines.rolling_origin

errors:
	$(PY) playlm.pipelines.error_analysis --model m3_gbm_B_full_mask1999

m4:  # needs m3 test predictions for the comparison
	for st in tune variants curve final; do $(PY) playlm.pipelines.m4_sequence --stage $$st || exit 1; done

regime:
	$(PY) playlm.pipelines.regime_adaptation --stage select
	$(PY) playlm.pipelines.regime_adaptation --stage final

showcase:  # needs regime predictions
	$(PY) playlm.pipelines.showcase_figures

league:  # Sprint 5; the play-caller predict stage takes ~3 h (resumable)
	$(PY) playlm.pipelines.seattle_context
	for st in predict pooled report; do $(PY) playlm.pipelines.playcaller_study --stage $$st || exit 1; done

# Sprint 6 live forecasting (not part of `all`): freeze before the game, score after.
# Commit experiments/live/$(GAME)/manifest.json between the two steps.
live-freeze:
	$(PY) playlm.pipelines.live --stage freeze --game $(GAME)

live-score:
	$(PY) playlm.pipelines.live --stage score --game $(GAME)

live-league-freeze:  # e.g. make live-league-freeze SEASON=2026 WEEK=15
	$(PY) playlm.pipelines.live_league --stage freeze --season $(SEASON) --week $(WEEK)

live-league-score:
	$(PY) playlm.pipelines.live_league --stage score --season $(SEASON) --week $(WEEK)
