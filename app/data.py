"""Data loading utilities for the Decision Tree Regression project."""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_california_housing(sample_size: Optional[int] = None, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the California Housing dataset as a pandas DataFrame and Series.

    The dataset is downloaded via scikit-learn's :func:`fetch_california_housing`.
    An optional ``sample_size`` is provided to keep runtime small during testing
    or quick demonstrations. When provided, rows are sampled without replacement
    using the given ``random_state``.

    Parameters
    ----------
    sample_size:
        Number of rows to sample from the full dataset. If ``None``, the full
        dataset is returned.
    random_state:
        Seed used when sampling a subset of rows.

    Returns
    -------
    Tuple[pd.DataFrame, pd.Series]
        ``X`` containing the feature matrix and ``y`` containing the target
        median house value.
    """

    dataset = fetch_california_housing(as_frame=True)
    X: pd.DataFrame = dataset.data
    y: pd.Series = dataset.target

    if sample_size is not None and sample_size < len(X):
        X = X.sample(n=sample_size, random_state=random_state)
        y = y.loc[X.index]

    return X.reset_index(drop=True), y.reset_index(drop=True)
