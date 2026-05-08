"""04 · Ablations.

Runs the loop under several feedback regimes and seeds, then writes a single
comparison CSV under results/runs/_ablations/.

Supports --generator mixup --mixup-lambda X for Pareto frontier exploration.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from footballllm.config import Config
from footballllm.utils import ensure_dir, get_logger


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--feedback", nargs="+",
                   default=["joint", "k_only", "u_only", "alternating"])
    p.add_argument("--generator", default="llm")
    p.add_argument("--mixup-lambda", type=float, default=None)
    args = p.parse_args()

    cfg = Config.load()
    log = get_logger("ablations")
    out_root = ensure_dir(cfg.resolve_path("paths.results_dir") / "_ablations" /
                          _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    summary_rows: list[dict] = []

    for fb in args.feedback:
        for seed in args.seeds:
            run_name = f"abl_{fb}_seed{seed}"
            cmd = [
                sys.executable, "scripts/03_run_loop.py",
                "--rounds", str(args.rounds),
                "--feedback", fb,
                "--generator", args.generator,
                "--seed", str(seed),
                "--run-name", run_name,
            ]
            if args.mixup_lambda is not None:
                cmd += ["--mixup-lambda", str(args.mixup_lambda)]
            log.info("running: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)

            # Find the most recent matching dir
            runs_dir = Path(cfg.resolve_path("paths.results_dir"))
            cand = sorted(runs_dir.glob(f"{run_name}_*"), key=lambda p: p.stat().st_mtime)
            if not cand:
                log.warning("no run dir for %s", run_name)
                continue
            best = cand[-1] / "best.json"
            if not best.exists():
                log.warning("no best.json in %s", cand[-1])
                continue
            data = json.loads(best.read_text(encoding="utf-8"))
            summary_rows.append({
                "feedback": fb, "seed": seed,
                "generator": args.generator,
                "mixup_lambda": args.mixup_lambda,
                "run_dir": str(cand[-1]),
                **data,
            })

    pd.DataFrame(summary_rows).to_csv(out_root / "ablation_summary.csv", index=False)
    log.info("wrote %s", out_root / "ablation_summary.csv")


if __name__ == "__main__":
    main()
