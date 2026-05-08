"""LLM clients used by the LLMGenerator.

The interface is intentionally minimal:
    client.complete(system: str, user: str) -> str

Three implementations:
    AnthropicClient  - prod, uses claude
    OpenAIClient     - prod, uses gpt
    MockClient       - deterministic, no network; returns a JSON spec built
                        from the empirical statistics of `real_train`.
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from ..data.schema import Schema

from ..utils.logging import get_logger

log = get_logger(__name__)


class LLMClient(ABC):
    name: str

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        ...


class AnthropicClient(LLMClient):
    name = "anthropic"

    def __init__(self, model: str, max_tokens: int, temperature: float,
                 timeout_s: int, max_retries: int, retry_backoff_s: int) -> None:
        from anthropic import Anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY is not set")
        self.client = Anthropic(api_key=api_key, timeout=timeout_s)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff = retry_backoff_s

    def complete(self, system: str, user: str) -> str:
        for attempt in range(1, self.max_retries + 1):
            try:
                msg = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                # Expect a single text block.
                return "".join(getattr(b, "text", "") for b in msg.content)
            except Exception as exc:  # noqa: BLE001
                log.warning("Anthropic attempt %d failed: %s", attempt, exc)
                if attempt == self.max_retries:
                    raise
                time.sleep(self.backoff * attempt)
        return ""


class OpenAIClient(LLMClient):
    name = "openai"

    def __init__(self, model: str, max_tokens: int, temperature: float,
                 timeout_s: int, max_retries: int, retry_backoff_s: int,
                 base_url: str | None = None,
                 extra_body: dict | None = None) -> None:
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY is not set")
        init_kw = {"api_key": api_key, "timeout": timeout_s}
        if base_url is not None:
            init_kw["base_url"] = base_url
        self.client = OpenAI(**init_kw)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff = retry_backoff_s
        self.extra_body = extra_body

    def complete(self, system: str, user: str) -> str:
        for attempt in range(1, self.max_retries + 1):
            try:
                create_kw: dict = {
                    "model": self.model,
                    "max_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user",   "content": user},
                    ],
                }
                if self.extra_body:
                    create_kw["extra_body"] = self.extra_body
                resp = self.client.chat.completions.create(**create_kw)
                msg = resp.choices[0].message
                content = getattr(msg, "content", "") or ""
                # DeepSeek V4 Pro thinking mode may put content elsewhere.
                if not content:
                    content = getattr(msg, "reasoning_content", "") or ""
                if not content:
                    log.warning("OpenAI-compat response had empty content; msg keys: %s",
                                [k for k in dir(msg) if not k.startswith("_")])
                return content
            except Exception as exc:  # noqa: BLE001
                log.warning("OpenAI attempt %d failed: %s", attempt, exc)
                if attempt == self.max_retries:
                    raise
                time.sleep(self.backoff * attempt)
        return ""


class MockClient(LLMClient):
    """Deterministic stub. Returns the empirical spec from real_train but
    perturbed by a small noise factor so successive rounds are not identical."""

    name = "mock"

    def __init__(self, real_train: "pd.DataFrame", schema: "Schema",
                 *, noise_scale: float = 0.05, seed: int = 0) -> None:
        from .sampler import empirical_spec_from_real
        self.spec = empirical_spec_from_real(real_train, schema)
        self.noise_scale = noise_scale
        self.seed = seed
        self._round = 0

    def complete(self, system: str, user: str) -> str:
        # Apply small drift so the loop sees variation across rounds.
        import copy
        import random as _r
        rnd = _r.Random(self.seed + self._round)
        self._round += 1
        out = copy.deepcopy(self.spec)
        for cell, stats in out.cell_stats.items():
            for f, st in stats.items():
                st["mean"] = float(st["mean"]) * (1 + self.noise_scale * (rnd.random() - 0.5))
                st["std"]  = max(float(st["std"]) * (1 + self.noise_scale * (rnd.random() - 0.5)), 1e-3)
        out.notes = f"mock-round-{self._round}"
        return json.dumps(out.to_jsonable())


def build_llm_client(cfg, *, real_train=None, schema=None) -> LLMClient:
    """Factory that picks an implementation based on config + env."""
    provider = cfg.get("llm.provider", "mock")
    retries = int(cfg.get("llm.max_retries", 3))
    backoff = int(cfg.get("llm.retry_backoff_s", 4))
    if provider == "anthropic":
        return AnthropicClient(
            model=cfg.get("llm.anthropic.model"),
            max_tokens=int(cfg.get("llm.anthropic.max_tokens", 8192)),
            temperature=float(cfg.get("llm.anthropic.temperature", 0.7)),
            timeout_s=int(cfg.get("llm.anthropic.timeout_s", 180)),
            max_retries=retries, retry_backoff_s=backoff,
        )
    if provider == "openai":
        return OpenAIClient(
            model=cfg.get("llm.openai.model"),
            max_tokens=int(cfg.get("llm.openai.max_tokens", 8192)),
            temperature=float(cfg.get("llm.openai.temperature", 0.7)),
            timeout_s=int(cfg.get("llm.openai.timeout_s", 180)),
            max_retries=retries, retry_backoff_s=backoff,
        )
    if provider == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise EnvironmentError("DEEPSEEK_API_KEY is not set")
        os.environ.setdefault("OPENAI_API_KEY", api_key)
        extra = {}
        re = cfg.get("llm.deepseek.reasoning_effort", "none")
        if re and re != "none":
            extra["thinking"] = {"type": "enabled"}
            extra["reasoning_effort"] = re
        return OpenAIClient(
            model=cfg.get("llm.deepseek.model"),
            max_tokens=int(cfg.get("llm.deepseek.max_tokens", 8192)),
            temperature=float(cfg.get("llm.deepseek.temperature", 0.7)),
            timeout_s=int(cfg.get("llm.deepseek.timeout_s", 300)),
            max_retries=retries, retry_backoff_s=backoff,
            base_url=cfg.get("llm.deepseek.base_url"),
            extra_body=extra or None,
        )
    if provider == "mock":
        if real_train is None or schema is None:
            raise ValueError("mock client needs real_train + schema")
        return MockClient(real_train, schema,
                          noise_scale=float(cfg.get("llm.mock.noise_scale", 0.05)),
                          seed=int(cfg.get("seed", 0)))
    raise ValueError(f"unknown llm.provider: {provider}")
