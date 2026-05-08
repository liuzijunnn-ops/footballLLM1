"""Loading the real CSV and producing reproducible train/holdout/test splits.

We split twice with sklearn's stratified split so the proportions stay exact:
    1. (train+holdout) vs test
    2. train vs holdout
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .schema import TARGET, coerce_dtypes


@dataclass(frozen=True)
class RealSplits:
    train: pd.DataFrame
    holdout: pd.DataFrame
    test: pd.DataFrame

    @property
    def all(self) -> pd.DataFrame:
        return pd.concat([self.train, self.holdout, self.test], ignore_index=True)

    def to_dir(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.train.to_csv(out_dir / "train.csv", index=False)
        self.holdout.to_csv(out_dir / "holdout.csv", index=False)
        self.test.to_csv(out_dir / "test.csv", index=False)

    @classmethod
    def from_dir(cls, in_dir: Path) -> "RealSplits":
        return cls(
            train=pd.read_csv(in_dir / "train.csv"),
            holdout=pd.read_csv(in_dir / "holdout.csv"),
            test=pd.read_csv(in_dir / "test.csv"),
        )


def load_real_data(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return coerce_dtypes(df)


def split_real_data(
    df: pd.DataFrame,
    *,
    train_frac: float,
    holdout_frac: float,
    test_frac: float,
    seed: int,
) -> RealSplits:
    if abs(train_frac + holdout_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1.0")
    rest, test = train_test_split(
        df, test_size=test_frac, stratify=df[TARGET], random_state=seed
    )
    holdout_rel = holdout_frac / (train_frac + holdout_frac)
    train, holdout = train_test_split(
        rest, test_size=holdout_rel, stratify=rest[TARGET], random_state=seed
    )
    return RealSplits(
        train=train.reset_index(drop=True),
        holdout=holdout.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
