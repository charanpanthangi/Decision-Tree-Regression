import pandas as pd

from app.data import load_california_housing


def test_load_california_housing_shapes():
    X, y = load_california_housing(sample_size=200)
    assert isinstance(X, pd.DataFrame)
    assert len(X) == len(y)
    assert X.shape[0] == 200
    assert y.shape[0] == 200
