"""03 · Run the closed loop.

Examples:
    python scripts/03_run_loop.py --rounds 6 --feedback joint
    python scripts/03_run_loop.py --rounds 6 --feedback k_only
    python scripts/03_run_loop.py --rounds 6 --feedback alternating
    LLM_PROVIDER=mock python scripts/03_run_loop.py --rounds 3
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os

from footballllm.config import Config
from footballllm.data.schema import build_schema
from footballllm.data.splits import RealSplits
from footballllm.feedback.prompt_builder import PromptBuilder
from footballllm.generators.llm import LLMGenerator
from footballllm.generators.llm_clients import build_llm_client
from footballllm.generators.mixup import MixupGenerator
from footballllm.generators.tvae import TVAEGenerator
from footballllm.metrics.joint import JointWeights
from footballllm.pipeline.early_stop import EarlyStopper
from footballllm.pipeline.loop import ClosedLoop
from footballllm.utils import ensure_dir, get_logger, set_global_seed


def _build_generator(kind: str, schema, splits, cfg, seed: int,
                     mixup_lambda: float | None = None):
    if kind == "tvae":
        return TVAEGenerator(schema, seed=seed,
                             epochs=int(cfg.get("xgb.tvae_epochs", 200))).fit(splits.train)
    if kind == "llm":
        client = build_llm_client(cfg, real_train=splits.train, schema=schema)
        return LLMGenerator(schema, client=client, seed=seed).fit(splits.train)
    if kind == "mixup":
        lam = mixup_lambda if mixup_lambda is not None else float(cfg.get("generator.mixup_lambda", 0.5))
        client = build_llm_client(cfg, real_train=splits.train, schema=schema)
        gen_a = LLMGenerator(schema, client=client, seed=seed)
        gen_b = TVAEGenerator(schema, seed=seed,
                              epochs=int(cfg.get("xgb.tvae_epochs", 200)))
        return MixupGenerator(schema, gen_a=gen_a, gen_b=gen_b,
                              lam=lam, seed=seed).fit(splits.train)
    raise ValueError(f"unknown generator kind: {kind}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rounds",   type=int, default=None)
    p.add_argument("--feedback", choices=["joint", "k_only", "u_only",
                                           "alternating", "none"], default=None)
    p.add_argument("--generator", choices=["llm", "tvae", "mixup"], default=None)
    p.add_argument("--mixup-lambda", type=float, default=None)
    p.add_argument("--seed",     type=int, default=None)
    p.add_argument("--n-synth",  type=int, default=None)
    p.add_argument("--run-name", type=str, default=None)
    args = p.parse_args()

    cfg = Config.load()
    log = get_logger("loop", cfg.get("logging.level", "INFO"))
    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0))
    set_global_seed(seed)

    schema = build_schema(cfg)
    splits = RealSplits.from_dir(cfg.resolve_path("paths.processed_dir"))

    rounds = args.rounds or int(cfg.get("rounds", 6))
    feedback = args.feedback or cfg.get("feedback.mode", "joint")
    gen_kind = args.generator or cfg.get("generator.kind", "llm")
    n_synth = args.n_synth or int(cfg.get("n_synth", 800))

    run_name = args.run_name or cfg.get("run_name", "run")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = ensure_dir(cfg.resolve_path("paths.results_dir") /
                         f"{run_name}_{gen_kind}_{feedback}_seed{seed}_{stamp}")
    log.info("provider=%s gen=%s rounds=%d feedback=%s run_dir=%s",
             os.environ.get("LLM_PROVIDER", cfg.get("llm.provider")),
             gen_kind, rounds, feedback, run_dir)

    generator = _build_generator(gen_kind, schema, splits, cfg, seed,
                                 mixup_lambda=args.mixup_lambda)
    builder = PromptBuilder(cfg.resolve_path("paths.prompts_dir"))
    weights = JointWeights(
        alpha=float(cfg.get("joint.alpha")),
        beta=float(cfg.get("joint.beta")),
        gamma=float(cfg.get("joint.gamma")),
        delta=float(cfg.get("joint.delta")),
    )
    early = EarlyStopper(
        patience=int(cfg.get("early_stop.patience", 2)),
        min_rounds=int(cfg.get("early_stop.min_rounds", 2)),
        gam_check_after=int(cfg.get("early_stop.gam_check_after", 4)),
    )

    loop = ClosedLoop(
        schema=schema, splits=splits, generator=generator,
        prompt_builder=builder, weights=weights, early_stopper=early,
        cfg=cfg, run_dir=run_dir,
    )
    artifact = loop.run(
        rounds=rounds, feedback_mode=feedback,
        n_synth=n_synth, xgb_params=cfg["xgb"],
    )
    best = artifact.best
    if best is not None:
        log.info("BEST round=%d J=%.4f rho=%.4f AUC=%.4f ECE=%.4f",
                 best.round_idx, best.metrics["J"], best.metrics["rho"],
                 best.metrics["auc"], best.metrics["ece"])


if __name__ == "__main__":
    main()
