"""Generator interface used by the loop."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ..data.schema import Schema


@dataclass
class GenerationSpec:
    """JSON-serialisable description of *what to sample*.

    Used as state passed between rounds. Different generators consume
    different fields:
        - tvae    ignores everything except n
        - llm     reads the whole spec (per-cell stats and correlations)
        - mockllm reuses the previous spec and adds noise
    """

    n_per_cell: dict[tuple[str, int], int] = field(default_factory=dict)
    cell_stats: dict[tuple[str, int], dict[str, dict[str, float]]] = field(default_factory=dict)
    cell_corr: dict[tuple[str, int], list[dict[str, Any]]] = field(default_factory=dict)
    notes: str = ""

    def to_jsonable(self) -> dict:
        def k(t):  # tuple key -> stringified
            return f"{t[0]}|{t[1]}"
        return {
            "n_per_cell": {k(t): v for t, v in self.n_per_cell.items()},
            "cell_stats": {k(t): v for t, v in self.cell_stats.items()},
            "cell_corr":  {k(t): v for t, v in self.cell_corr.items()},
            "notes":      self.notes,
        }

    @classmethod
    def from_jsonable(cls, data: dict) -> "GenerationSpec":
        def parse(s: str) -> tuple[str, int]:
            pos, lab = s.split("|")
            return pos, int(lab)
        return cls(
            n_per_cell={parse(k): v for k, v in data.get("n_per_cell", {}).items()},
            cell_stats={parse(k): v for k, v in data.get("cell_stats", {}).items()},
            cell_corr={parse(k): v for k, v in data.get("cell_corr", {}).items()},
            notes=data.get("notes", ""),
        )


class BaseGenerator(ABC):
    name: str

    def __init__(self, schema: Schema, *, seed: int = 0) -> None:
        self.schema = schema
        self.seed = seed

    @abstractmethod
    def fit(self, real_train: pd.DataFrame) -> "BaseGenerator":
        ...

    @abstractmethod
    def generate(self, *, n: int, spec: GenerationSpec | None = None) -> pd.DataFrame:
        ...
