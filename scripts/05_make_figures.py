"""05 · Figures.

Reads results/runs/<run_dir>/summary.csv and emits round-by-round trajectory
plots for J, rho, AUC, ECE. Optionally overlays multiple runs / baselines.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from footballllm.config import Config
from footballllm.utils import ensure_dir, get_logger


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True,
                   help="one or more results/runs/<dir> paths")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    cfg = Config.load()
    log = get_logger("figures")
    out = ensure_dir(Path(args.out_dir) if args.out_dir
                      else cfg.resolve_path("paths.figures_dir"))

    metrics = ["J", "rho", "auc", "ece", "sigma_diff"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.5))
    if len(metrics) == 1:
        axes = [axes]

    for run in args.runs:
        sp = Path(run) / "summary.csv"
        if not sp.exists():
            log.warning("missing %s", sp); continue
        df = pd.read_csv(sp)
        label = Path(run).name
        for ax, m in zip(axes, metrics):
            if m in df.columns:
                ax.plot(df["round"], df[m], marker="o", label=label)
                ax.set_title(m)
                ax.set_xlabel("round")
                ax.grid(alpha=0.3)

    axes[-1].legend(fontsize=8, loc="best")
    plt.tight_layout()
    fp = out / "trajectories.png"
    fig.savefig(fp, dpi=160)
    log.info("wrote %s", fp)


if __name__ == "__main__":
    main()
