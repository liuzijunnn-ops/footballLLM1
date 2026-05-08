"""01 · Prepare data.

Reads data/raw/data.csv, splits stratified train/holdout/test, writes the
three CSVs to data/processed/.
"""
from __future__ import annotations

import argparse

from footballllm.config import Config
from footballllm.data.splits import load_real_data, split_real_data
from footballllm.utils import ensure_dir, get_logger, set_global_seed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    cfg = Config.load()
    log = get_logger("prepare", cfg.get("logging.level", "INFO"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    set_global_seed(seed)

    raw_path = cfg.resolve_path("paths.raw_csv")
    out_dir = ensure_dir(cfg.resolve_path("paths.processed_dir"))

    df = load_real_data(raw_path)
    log.info("loaded real data: %s rows × %s cols", len(df), df.shape[1])

    splits = split_real_data(
        df,
        train_frac=float(cfg.get("data.split.train_frac")),
        holdout_frac=float(cfg.get("data.split.holdout_frac")),
        test_frac=float(cfg.get("data.split.test_frac")),
        seed=seed,
    )
    splits.to_dir(out_dir)
    log.info(
        "wrote train=%d holdout=%d test=%d to %s",
        len(splits.train), len(splits.holdout), len(splits.test), out_dir,
    )


if __name__ == "__main__":
    main()
