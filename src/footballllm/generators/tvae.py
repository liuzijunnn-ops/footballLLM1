"""TVAE baseline generator (CTGAN package)."""
from __future__ import annotations

import pandas as pd
from ctgan import TVAE

from ..data.schema import Schema
from .base import BaseGenerator, GenerationSpec


class TVAEGenerator(BaseGenerator):
    name = "tvae"

    def __init__(
        self,
        schema: Schema,
        *,
        seed: int = 0,
        epochs: int = 200,
        batch_size: int = 256,
    ) -> None:
        super().__init__(schema, seed=seed)
        self._model: TVAE | None = None
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, real_train: pd.DataFrame) -> "TVAEGenerator":
        # CTGAN-package TVAE expects discrete columns by name.
        discrete_cols = [c for c in self.schema.cat_cols if c in real_train.columns]
        discrete_cols += [c for c in self.schema.binary_int_cols if c in real_train.columns]
        self._model = TVAE(epochs=self.epochs, batch_size=self.batch_size, verbose=False)
        self._model.fit(real_train, discrete_columns=discrete_cols)
        return self

    def generate(self, *, n: int, spec: GenerationSpec | None = None) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("TVAEGenerator.fit() must be called before generate()")
        return self._model.sample(n)
