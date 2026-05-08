"""LLM-driven parametric generator.

The LLM doesn't emit raw rows. Instead it emits a JSON GenerationSpec — per
(Position, Injury) cell stats and correlations — which the local Gaussian
copula sampler turns into rows. This:
    - keeps token cost bounded and predictable,
    - removes LLM arithmetic errors from the data,
    - lets us layer hard constraints downstream.

If the LLM output cannot be parsed we fall back to the previously-known good
spec and log a warning.
"""
from __future__ import annotations

import json
import re

import pandas as pd

from ..data.schema import Schema
from ..utils.logging import get_logger
from .base import BaseGenerator, GenerationSpec
from .llm_clients import LLMClient
from .sampler import empirical_spec_from_real, sample_from_spec

log = get_logger(__name__)


class LLMGenerator(BaseGenerator):
    name = "llm"

    def __init__(
        self,
        schema: Schema,
        *,
        client: LLMClient,
        seed: int = 0,
    ) -> None:
        super().__init__(schema, seed=seed)
        self.client = client
        self._fallback_spec: GenerationSpec | None = None
        self._last_user_prompt: str = ""
        self._last_system_prompt: str = ""

    # -- API ------------------------------------------------------------------

    def fit(self, real_train: pd.DataFrame) -> "LLMGenerator":
        self._fallback_spec = empirical_spec_from_real(real_train, self.schema)
        return self

    def set_prompts(self, system: str, user: str) -> None:
        self._last_system_prompt = system
        self._last_user_prompt = user

    def generate(self, *, n: int, spec: GenerationSpec | None = None) -> pd.DataFrame:
        if spec is None:
            if not self._last_user_prompt:
                spec = self._fallback_spec or GenerationSpec()
            else:
                spec = self._call_llm()
        return sample_from_spec(self.schema, spec, seed=self.seed, target_n=n)

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _parse_spec(text: str):
        """Returns (spec, error_string).  spec is None on failure."""
        if not text:
            return None, "empty text"
        # Strip markdown code fences if present.
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\n?\s*```\s*$", "", cleaned, flags=re.MULTILINE)
        last_err = ""
        for candidate in (cleaned, text):
            try:
                data = json.loads(candidate)
                return GenerationSpec.from_jsonable(data), ""
            except json.JSONDecodeError as e:
                last_err = f"JSONDecodeError: {e}"
                match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
                if match:
                    try:
                        data = json.loads(match.group(0))
                        return GenerationSpec.from_jsonable(data), ""
                    except json.JSONDecodeError as e2:
                        last_err = f"JSONDecodeError(regex): {e2}"
                    except Exception as e2:
                        last_err = f"from_jsonable(regex): {type(e2).__name__}: {e2}"
            except Exception as e:
                last_err = f"from_jsonable: {type(e).__name__}: {e}"
        return None, last_err

    def _call_llm(self) -> GenerationSpec:
        try:
            text = self.client.complete(self._last_system_prompt, self._last_user_prompt)
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM call failed (%s); using fallback spec", exc)
            return self._fallback_spec or GenerationSpec()

        spec, err = self._parse_spec(text)
        if spec is None:
            snippet = text[:500].replace("\n", "\\n")
            log.warning("LLM unparsable (len=%d) %s | first 500: %s", len(text), err, snippet)
            return self._fallback_spec or GenerationSpec()
        return spec
