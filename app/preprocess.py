"""Preprocessing utilities for splitting the data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitData:
    """Container for train/test split results."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_features: bool = False,
) -> Tuple[SplitData, StandardScaler | None]:
    """
    Split the dataset into train and test sets with an optional scaler.

    Decision trees are scale-invariant because they rely on relative ordering
    rather than absolute feature magnitudes. Scaling is therefore optional and
    disabled by default, but included here to show how it would be wired in a
    broader ML pipeline.

    Parameters
    ----------
    X, y:
        Feature matrix and target series.
    test_size:
        Proportion of the dataset reserved for testing.
    random_state:
        Seed for reproducible splits.
    scale_features:
        Whether to standardize features. Defaults to ``False`` because decision
        trees do not require scaling.

    Returns
    -------
    Tuple[SplitData, StandardScaler | None]
        A :class:`SplitData` instance and an optional fitted scaler.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = None
    if scale_features:
        scaler = StandardScaler()
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test), columns=X.columns, index=X_test.index
        )

    split = SplitData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    return split, scaler
