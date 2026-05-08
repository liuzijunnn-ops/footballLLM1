"""Render the per-round LLM prompt from the K + U feedback signals.

The prompt is a Jinja2 template located at prompts/round_template.j2. Keeping
templates external means we can iterate on prompt wording without editing
Python.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from ..data.schema import POSITIONS, Schema
from .error_mining import ErrorClusterReport
from .shap_gap import ShapGap
from .structure_gap import StructureGap


@dataclass
class FeedbackBundle:
    round_idx: int
    mode: str                            # joint | k_only | u_only | alternating | none
    shap_gap: ShapGap | None
    structure_gap: StructureGap | None
    error_report: ErrorClusterReport | None
    constraint_violations: dict[str, float]
    metrics: dict[str, float]            # last round J / rho / auc / etc.


class PromptBuilder:
    """Loads the Jinja2 templates once and renders prompts on demand."""

    def __init__(self, prompts_dir: Path) -> None:
        self.prompts_dir = Path(prompts_dir)
        self.env = Environment(
            loader=FileSystemLoader(str(self.prompts_dir)),
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def system_prompt(self, schema: Schema) -> str:
        tpl = self.env.get_template("system.j2")
        return tpl.render(positions=list(POSITIONS), schema=schema)

    def round_prompt(self, fb: FeedbackBundle, schema: Schema, n_synth: int) -> str:
        tpl = self.env.get_template("round_template.j2")
        return tpl.render(
            fb=fb,
            schema=schema,
            n_synth=n_synth,
            include_k=fb.mode in ("joint", "k_only", "alternating-k"),
            include_u=fb.mode in ("joint", "u_only", "alternating-u"),
            shap_top=_shap_top_lines(fb.shap_gap),
            corr_lines=_corr_lines(fb.structure_gap),
            error_lines=_error_lines(fb.error_report),
            boundary_lines=_boundary_lines(fb.error_report),
            constraint_lines=_constraint_lines(fb.constraint_violations),
            metric_lines=_metric_lines(fb.metrics),
        )


# ----------------------------------------------------------------------- helpers

def _shap_top_lines(gap: ShapGap | None, k: int = 8) -> list[str]:
    if gap is None or gap.rank_delta.empty:
        return []
    out = [f"SHAP rank Spearman ρ vs real = {gap.rho:.3f}"]
    for _, row in gap.rank_delta.head(k).iterrows():
        out.append(
            f"  - {row.feature}: real_rank={int(row.rank_real)} "
            f"syn_rank={int(row.rank_syn)} (Δ={int(row.delta):+d})"
        )
    return out


def _corr_lines(gap: StructureGap | None) -> list[str]:
    if gap is None or gap.top_pair_deltas.empty:
        return []
    out = [f"Σ Frobenius diff = {gap.sigma_diff:.3f} (real norm {gap.sigma_norm:.3f})",
           "Top pairwise correlation deltas (synth − real):"]
    for _, row in gap.top_pair_deltas.iterrows():
        out.append(
            f"  - {row.a} × {row.b}: real ρ={row.rho_real:+.2f}  "
            f"syn ρ={row.rho_syn:+.2f}  Δ={row.delta:+.2f}"
        )
    return out


def _error_lines(report: ErrorClusterReport | None) -> list[str]:
    if report is None or not report.clusters:
        return []
    out = [f"Holdout errors: {report.n_errors}; clusters:"]
    for c in report.clusters:
        feats = list(c.profile.items())[:4]
        feat_str = ", ".join(
            f"{k} {v['mean']:.1f}±{v['std']:.1f}" for k, v in feats
        )
        out.append(
            f"  - cluster {c.cluster_id} (n={c.n}, mostly {c.typical_position}, "
            f"true={c.typical_label}, pred={c.typical_pred}): {feat_str}"
        )
    return out


def _boundary_lines(report: ErrorClusterReport | None) -> list[str]:
    if report is None or not report.boundary_summary:
        return []
    out = [f"Boundary samples (|p−0.5|<window): n={report.n_boundary}"]
    for k, v in list(report.boundary_summary.items())[:5]:
        out.append(f"  - {k} {v['mean']:.1f} ± {v['std']:.1f}")
    return out


def _constraint_lines(viol: dict[str, float]) -> list[str]:
    if not viol:
        return []
    return [f"  - {k}: {v:.1%}" for k, v in viol.items() if v > 0]


def _metric_lines(m: dict[str, float]) -> list[str]:
    if not m:
        return []
    keys = ["J", "rho", "auc", "ece", "sigma_diff"]
    return [f"  - {k}={m[k]:.3f}" for k in keys if k in m]


def render_table(df: pd.DataFrame, max_rows: int = 8) -> str:
    """Convenience used by the system prompt to print the schema table."""
    return df.head(max_rows).to_string(index=False)
