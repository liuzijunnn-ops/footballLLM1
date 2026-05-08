"""06 · Pareto frontier sweep.

Runs the mixup generator across a range of λ values to trace the
interpretability–utility frontier (ρ on x-axis, AUC on y-axis).

Each λ sweeps the mixup ratio between LLM-generated data and TVAE-generated
data:
    λ = 0.0 → pure TVAE
    λ = 1.0 → pure LLM
    Intermediate λ blends both sources.

For each λ we run the full closed loop (default: u_only feedback, 5 seeds)
and collect the best (ρ, AUC) pair.

Usage:
    python scripts/06_pareto_sweep.py
    python scripts/06_pareto_sweep.py --feedback u_only --seeds 0 1 2 --rounds 10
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


# Default λ values spanning the full mixup range.
DEFAULT_LAMBDAS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lambdas", type=float, nargs="+", default=DEFAULT_LAMBDAS,
                   help="Mixup λ values to sweep (0.0 = pure TVAE, 1.0 = pure LLM)")
    p.add_argument("--feedback", default="u_only",
                   help="Feedback mode for each run")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--rounds", type=int, default=10)
    args = p.parse_args()

    cfg = Config.load()
    log = get_logger("pareto")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ensure_dir(cfg.resolve_path("paths.results_dir") / "_pareto" / stamp)
    all_rows: list[dict] = []

    for lam in args.lambdas:
        log.info("===== λ = %.1f =====", lam)
        for seed in args.seeds:
            run_name = f"pareto_lam{lam}_seed{seed}"
            cmd = [
                sys.executable, "scripts/03_run_loop.py",
                "--rounds", str(args.rounds),
                "--feedback", args.feedback,
                "--generator", "mixup",
                "--mixup-lambda", str(lam),
                "--seed", str(seed),
                "--run-name", run_name,
            ]
            log.info("running: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)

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
            all_rows.append({
                "lambda": lam, "seed": seed, "feedback": args.feedback,
                "run_dir": str(cand[-1]),
                "J": data.get("J"), "rho": data.get("rho"),
                "auc": data.get("auc"), "ece": data.get("ece"),
                "best_round": data.get("best_round"),
            })

    # ---- Aggregate & save ---------------------------------------------------
    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "pareto_raw.csv", index=False)

    agg = df.groupby("lambda").agg(
        J_mean=("J", "mean"), J_std=("J", "std"),
        rho_mean=("rho", "mean"), rho_std=("rho", "std"),
        auc_mean=("auc", "mean"), auc_std=("auc", "std"),
        ece_mean=("ece", "mean"),
        n_seeds=("seed", "count"),
    ).reset_index()
    agg.to_csv(out_dir / "pareto_summary.csv", index=False)

    log.info("===== Pareto frontier summary =====")
    for _, row in agg.iterrows():
        log.info("λ=%.1f  ρ=%.4f±%.4f  AUC=%.4f±%.4f  ECE=%.4f  J=%.4f",
                 row["lambda"], row["rho_mean"], row["rho_std"],
                 row["auc_mean"], row["auc_std"], row["ece_mean"], row["J_mean"])

    log.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
