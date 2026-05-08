"""Convex-mix two trained generators.

Sample n*lambda rows from generator A and n*(1-lambda) rows from generator
B, concatenate, shuffle. We do *not* mixup at the row level (that would
break categorical Position); we mix at the dataset level.
"""
from __future__ import annotations

import pandas as pd

from ..data.schema import Schema
from .base import BaseGenerator, GenerationSpec


class MixupGenerator(BaseGenerator):
    name = "mixup"

    def __init__(
        self,
        schema: Schema,
        *,
        gen_a: BaseGenerator,
        gen_b: BaseGenerator,
        lam: float = 0.5,
        seed: int = 0,
    ) -> None:
        super().__init__(schema, seed=seed)
        if not (0.0 <= lam <= 1.0):
            raise ValueError("lam must be in [0,1]")
        self.gen_a = gen_a
        self.gen_b = gen_b
        self.lam = lam

    def fit(self, real_train: pd.DataFrame) -> "MixupGenerator":
        self.gen_a.fit(real_train)
        self.gen_b.fit(real_train)
        return self

    def generate(self, *, n: int, spec: GenerationSpec | None = None) -> pd.DataFrame:
        n_a = int(round(n * self.lam))
        n_b = n - n_a
        parts: list[pd.DataFrame] = []
        if n_a > 0:
            parts.append(self.gen_a.generate(n=n_a, spec=spec))
        if n_b > 0:
            parts.append(self.gen_b.generate(n=n_b, spec=spec))
        out = pd.concat(parts, ignore_index=True)
        return out.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
