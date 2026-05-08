"""End-to-end closed-loop runner.

Responsibilities:
    - manage round-by-round state,
    - call the generator with the prompt produced in the previous round,
    - persist artifacts under results/runs/<run_name>/round_<n>/,
    - apply early-stop criterion.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..data.schema import Schema
from ..data.splits import RealSplits
from ..feedback.prompt_builder import PromptBuilder
from ..generators.base import BaseGenerator
from ..generators.llm import LLMGenerator
from ..metrics.joint import JointWeights
from ..utils.io import dump_json, ensure_dir
from ..utils.logging import get_logger
from .early_stop import EarlyStopper
from .round import RoundResult, run_round

log = get_logger(__name__)


@dataclass
class LoopArtifact:
    run_dir: Path
    round_results: list[RoundResult] = field(default_factory=list)

    @property
    def j_history(self) -> list[float]:
        return [r.metrics["J"] for r in self.round_results]

    @property
    def best(self) -> RoundResult | None:
        if not self.round_results:
            return None
        return max(self.round_results, key=lambda r: r.metrics["J"])


class ClosedLoop:
    def __init__(
        self,
        *,
        schema: Schema,
        splits: RealSplits,
        generator: BaseGenerator,
        prompt_builder: PromptBuilder,
        weights: JointWeights,
        early_stopper: EarlyStopper,
        cfg,
        run_dir: Path,
    ) -> None:
        self.schema = schema
        self.splits = splits
        self.generator = generator
        self.prompt_builder = prompt_builder
        self.weights = weights
        self.early_stopper = early_stopper
        self.cfg = cfg
        self.run_dir = ensure_dir(run_dir)

    def run(
        self,
        *,
        rounds: int,
        feedback_mode: str,
        n_synth: int,
        xgb_params: dict,
    ) -> LoopArtifact:
        artifact = LoopArtifact(run_dir=self.run_dir)
        system_prompt = self.prompt_builder.system_prompt(self.schema)

        for r in range(rounds):
            log.info("===== round %d / %d =====", r, rounds - 1)
            if isinstance(self.generator, LLMGenerator) and r == 0:
                # Round 0 = no feedback yet, prompt only declares schema.
                self.generator.set_prompts(
                    system=system_prompt,
                    user=_round_zero_user_prompt(self.schema, n_synth),
                )
            res = run_round(
                round_idx=r,
                schema=self.schema,
                splits=self.splits,
                generator=self.generator,
                n_synth=n_synth,
                xgb_params=xgb_params,
                weights=self.weights,
                feedback_mode=_mode_for_round(feedback_mode, r),
                prompt_builder=self.prompt_builder,
                cfg=self.cfg,
            )
            self._persist_round(r, res, system_prompt)
            artifact.round_results.append(res)

            # Hand the next prompt to the LLM generator (if any).
            if isinstance(self.generator, LLMGenerator):
                self.generator.set_prompts(
                    system=system_prompt,
                    user=res.next_prompt,
                )

            stop, reason = self.early_stopper.should_stop(artifact.j_history)
            log.info("J=%.4f  stop=%s  reason=%s", res.metrics["J"], stop, reason)
            if stop:
                log.info("early stopping after round %d (%s)", r, reason)
                break

        self._persist_summary(artifact)
        return artifact

    # ------------------------------------------------------------------ persistence

    def _persist_round(self, idx: int, res: RoundResult, system_prompt: str) -> None:
        rdir = ensure_dir(self.run_dir / f"round_{idx:02d}")
        res.syn.to_csv(rdir / "synthetic.csv", index=False)
        dump_json({**res.metrics, **res.util}, rdir / "metrics.json")
        res.shap_gap.rank_delta.to_csv(rdir / "shap_rank_delta.csv", index=False)
        res.structure_gap.top_pair_deltas.to_csv(rdir / "corr_pair_delta.csv", index=False)
        dump_json([_cluster_to_dict(c) for c in res.error_report.clusters],
                  rdir / "error_clusters.json")
        dump_json(res.constraint_violations, rdir / "constraint_violations.json")
        (rdir / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")
        (rdir / "next_prompt.txt").write_text(res.next_prompt, encoding="utf-8")

    def _persist_summary(self, art: LoopArtifact) -> None:
        rows = []
        for r in art.round_results:
            rows.append({
                "round": r.round_idx,
                **r.metrics,
                **{f"util_{k}": v for k, v in r.util.items()},
                "n_errors": r.error_report.n_errors,
                "n_boundary": r.error_report.n_boundary,
                **{f"viol_{k}": v for k, v in r.constraint_violations.items()},
            })
        pd.DataFrame(rows).to_csv(self.run_dir / "summary.csv", index=False)
        if art.best is not None:
            dump_json(
                {"best_round": art.best.round_idx, **art.best.metrics, **art.best.util},
                self.run_dir / "best.json",
            )


def _mode_for_round(mode: str, round_idx: int) -> str:
    if mode == "alternating":
        return "alternating-k" if round_idx % 2 == 0 else "alternating-u"
    return mode


def _round_zero_user_prompt(schema: Schema, n_synth: int) -> str:
    return (
        "Round 0: produce an initial generation policy as JSON.\n"
        f"Generate per-cell statistics for {len(schema.positions)}×2 cells "
        "(Position × Injury_Next_Season).\n"
        f"Total target rows = {n_synth}."
    )


def _cluster_to_dict(c) -> dict:
    return {
        "cluster_id": c.cluster_id,
        "n": c.n,
        "typical_position": c.typical_position,
        "typical_label": c.typical_label,
        "typical_pred": c.typical_pred,
        "profile": c.profile,
    }
