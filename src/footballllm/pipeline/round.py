"""One round of the closed loop.

A round = generate → constrain → train → evaluate → compute K + U gaps →
build next-round prompt.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data.schema import Schema
from ..data.splits import RealSplits
from ..feedback.error_mining import ErrorClusterReport, mine_error_clusters
from ..feedback.prompt_builder import FeedbackBundle, PromptBuilder
from ..feedback.shap_gap import ShapGap, compute_shap_gap
from ..feedback.structure_gap import StructureGap, compute_structure_gap
from ..generators.base import BaseGenerator
from ..metrics.calibration import expected_calibration_error
from ..metrics.joint import JointWeights, joint_score
from ..metrics.utility import classification_metrics
from ..models.xgb import XGBModel, train_xgb
from ..postprocess.constraints import apply_constraints, violation_report


@dataclass
class RoundResult:
    round_idx: int
    syn: pd.DataFrame
    model: XGBModel
    metrics: dict[str, float]            # joint score + components
    util: dict[str, float]               # classification metrics
    shap_gap: ShapGap
    structure_gap: StructureGap
    error_report: ErrorClusterReport
    constraint_violations: dict[str, float]
    next_prompt: str
    next_mode: str


def run_round(
    *,
    round_idx: int,
    schema: Schema,
    splits: RealSplits,
    generator: BaseGenerator,
    n_synth: int,
    xgb_params: dict,
    weights: JointWeights,
    feedback_mode: str,                  # joint | k_only | u_only | alternating | none
    prompt_builder: PromptBuilder,
    cfg,
) -> RoundResult:
    # 1. generate + constraints
    raw_syn = generator.generate(n=n_synth)
    syn = apply_constraints(raw_syn, schema)
    if schema.target not in syn.columns:
        raise RuntimeError("generator returned no target column")
    # Run violation report on the *constrained* batch — what we report is the
    # residual rate after the post-processor has done its job, not the raw
    # LLM output (which legitimately omits BMI / may emit Warmup as float).
    constraint_viol = violation_report(syn, schema)

    # 2. fit XGB on syn, evaluate on real holdout
    model = train_xgb(syn, schema, xgb_params)
    proba = model.predict_proba(splits.holdout)
    util = classification_metrics(splits.holdout[schema.target].values, proba)
    ece, _ = expected_calibration_error(
        splits.holdout[schema.target].values, proba,
        n_bins=int(cfg.get("feedback.utility.ece_n_bins", 10)),
    )

    # 3. K-channel
    shap_gap = compute_shap_gap(
        schema=schema,
        real_train=splits.train,
        syn_train=syn,
        real_holdout=splits.holdout,
        xgb_params=xgb_params,
    )
    structure_gap = compute_structure_gap(splits.train, syn, schema,
                                          top_k=int(cfg.get("feedback.knowledge.top_pairs_for_corr_delta", 5)))

    # 4. U-channel
    err_report = mine_error_clusters(
        model=model, holdout=splits.holdout, schema=schema,
        n_clusters=int(cfg.get("feedback.utility.n_error_clusters", 6)),
        boundary_window=float(cfg.get("feedback.utility.boundary_window", 0.10)),
        seed=int(cfg.get("seed", 0)),
    )

    # 5. Joint J
    j = joint_score(
        rho=shap_gap.rho,
        auc=util["auc"],
        ece=ece,
        sigma_diff=structure_gap.sigma_diff,
        sigma_norm=structure_gap.sigma_norm,
        weights=weights,
    )

    # 6. Build next-round prompt
    next_mode = _resolve_alternating(feedback_mode, round_idx)
    bundle = FeedbackBundle(
        round_idx=round_idx + 1,
        mode=next_mode,
        shap_gap=shap_gap,
        structure_gap=structure_gap,
        error_report=err_report,
        constraint_violations=constraint_viol,
        metrics=j,
    )
    next_prompt = prompt_builder.round_prompt(bundle, schema, n_synth)

    return RoundResult(
        round_idx=round_idx,
        syn=syn,
        model=model,
        metrics=j,
        util=util,
        shap_gap=shap_gap,
        structure_gap=structure_gap,
        error_report=err_report,
        constraint_violations=constraint_viol,
        next_prompt=next_prompt,
        next_mode=next_mode,
    )


def _resolve_alternating(mode: str, round_idx: int) -> str:
    if mode != "alternating":
        return mode
    return "alternating-k" if round_idx % 2 == 0 else "alternating-u"
