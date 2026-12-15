"""Run one or more experiment configs.

Usage:
    uv run python -m playlm.pipelines.run_experiments experiments/configs/m2/*.toml [--final]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playlm.experiments import ExperimentConfig, run_experiment


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--final", action="store_true", help="also refit on train+val, score test")
    args = p.parse_args(argv)
    for path in args.configs:
        cfg = ExperimentConfig.from_toml(path)
        r = run_experiment(cfg, final=args.final)
        v = r["val"]
        line = (
            f"{cfg.name:<28} val  acc={v['accuracy']:.3f} ll={v['log_loss']:.4f} "
            f"brier={v['brier']:.4f} auc={v['auc']:.3f} ece={v['ece']:.3f}"
        )
        if args.final:
            t = r["test"]
            line += f" | test acc={t['accuracy']:.3f} ll={t['log_loss']:.4f} auc={t['auc']:.3f}"
        print(line)


if __name__ == "__main__":
    main()
