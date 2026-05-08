"""02 · Train baselines (Real and TVAE) and dump comparable metrics.

Evaluations:
    Real    → train XGB on real.train, evaluate on real.holdout (utility ceiling)
    TVAE    → fit TVAE on real.train, sample n_synth, train XGB, evaluate

Both runs report J components (rho, AUC, ECE, sigma) so they can be plotted
side-by-side with the LLM loop.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from footballllm.config import Config
from footballllm.data.schema import build_schema
from footballllm.data.splits import RealSplits
from footballllm.feedback.shap_gap import compute_shap_gap
from footballllm.feedback.structure_gap import compute_structure_gap
from footballllm.generators.tvae import TVAEGenerator
from footballllm.metrics.calibration import expected_calibration_error
from footballllm.metrics.joint import JointWeights, joint_score
from footballllm.metrics.utility import classification_metrics
from footballllm.models.xgb import train_xgb
from footballllm.postprocess.constraints import apply_constraints
from footballllm.utils import dump_json, ensure_dir, get_logger, set_global_seed


def _eval_on_holdout(model, splits, target):
    proba = model.predict_proba(splits.holdout)
    y = splits.holdout[target].values
    util = classification_metrics(y, proba)
    ece, _ = expected_calibration_error(y, proba)
    return util, ece


def _joint(rho, util, ece, sigma_diff, sigma_norm, weights):
    return joint_score(
        rho=rho, auc=util["auc"], ece=ece,
        sigma_diff=sigma_diff, sigma_norm=sigma_norm, weights=weights,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-synth", type=int, default=None)
    args = parser.parse_args()

    cfg = Config.load()
    log = get_logger("baseline", cfg.get("logging.level", "INFO"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    set_global_seed(seed)

    schema = build_schema(cfg)
    splits = RealSplits.from_dir(cfg.resolve_path("paths.processed_dir"))
    out_dir = ensure_dir(cfg.resolve_path("paths.results_dir") / "baselines")

    weights = JointWeights(
        alpha=float(cfg.get("joint.alpha")),
        beta=float(cfg.get("joint.beta")),
        gamma=float(cfg.get("joint.gamma")),
        delta=float(cfg.get("joint.delta")),
    )
    xgb_params = cfg["xgb"]
    n_synth = args.n_synth or int(cfg.get("n_synth", 800))

    summary: list[dict] = []

    # ---------- Real baseline ------------------------------------------------
    log.info(">>> Real baseline")
    real_model = train_xgb(splits.train, schema, xgb_params)
    util_real, ece_real = _eval_on_holdout(real_model, splits, schema.target)
    j_real = _joint(rho=1.0, util=util_real, ece=ece_real,
                    sigma_diff=0.0, sigma_norm=1.0, weights=weights)
    summary.append({"variant": "real", **j_real, **{f"util_{k}": v for k, v in util_real.items()}})
    log.info("real: AUC=%.4f ECE=%.4f", util_real["auc"], ece_real)

    # ---------- TVAE baseline ------------------------------------------------
    log.info(">>> TVAE baseline")
    tvae = TVAEGenerator(schema, seed=seed,
                         epochs=int(cfg.get("xgb.tvae_epochs", 200)),
                         batch_size=256).fit(splits.train)
    syn = apply_constraints(tvae.generate(n=n_synth), schema)

    syn_path = ensure_dir(cfg.resolve_path("paths.synthetic_dir")) / "tvae_baseline.csv"
    syn.to_csv(syn_path, index=False)

    tvae_model = train_xgb(syn, schema, xgb_params)
    util_tvae, ece_tvae = _eval_on_holdout(tvae_model, splits, schema.target)
    shap_g = compute_shap_gap(schema=schema, real_train=splits.train,
                              syn_train=syn, real_holdout=splits.holdout,
                              xgb_params=xgb_params)
    struct_g = compute_structure_gap(splits.train, syn, schema)
    j_tvae = _joint(rho=shap_g.rho, util=util_tvae, ece=ece_tvae,
                    sigma_diff=struct_g.sigma_diff,
                    sigma_norm=struct_g.sigma_norm,
                    weights=weights)
    summary.append({"variant": "tvae", **j_tvae, **{f"util_{k}": v for k, v in util_tvae.items()}})
    log.info("tvae: AUC=%.4f rho=%.4f ECE=%.4f Σdiff=%.3f",
             util_tvae["auc"], shap_g.rho, ece_tvae, struct_g.sigma_diff)

    pd.DataFrame(summary).to_csv(out_dir / "summary.csv", index=False)
    dump_json(summary, out_dir / "summary.json")
    log.info("wrote baseline summary to %s", out_dir)


if __name__ == "__main__":
    main()
