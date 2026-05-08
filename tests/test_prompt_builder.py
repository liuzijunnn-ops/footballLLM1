"""PromptBuilder rendering smoke tests (does not call the LLM)."""
from __future__ import annotations

from footballllm.feedback.prompt_builder import FeedbackBundle, PromptBuilder


def test_render_system(cfg, schema):
    pb = PromptBuilder(cfg.resolve_path("paths.prompts_dir"))
    s = pb.system_prompt(schema)
    assert "Forward" in s and "Injury_Next_Season" in s


def test_render_round_no_feedback(cfg, schema):
    pb = PromptBuilder(cfg.resolve_path("paths.prompts_dir"))
    fb = FeedbackBundle(
        round_idx=1, mode="none",
        shap_gap=None, structure_gap=None, error_report=None,
        constraint_violations={}, metrics={},
    )
    out = pb.round_prompt(fb, schema, n_synth=400)
    assert "Round 1 feedback" in out
    assert "JSON" in out
