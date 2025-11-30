"""Model creation utilities for Decision Tree Regression."""

from __future__ import annotations

from typing import Optional

from sklearn.tree import DecisionTreeRegressor


class DecisionTreeModel:
    """Wrapper around scikit-learn's :class:`DecisionTreeRegressor`."""

    def __init__(
        self,
        criterion: str = "squared_error",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.model = self._build_model()

    def _build_model(self) -> DecisionTreeRegressor:
        """Instantiate the decision tree regressor with configured hyperparameters."""

        return DecisionTreeRegressor(
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )

    def fit(self, X, y) -> None:
        """Fit the decision tree model."""

        self.model.fit(X, y)

    def predict(self, X):
        """Generate predictions using the fitted model."""

        return self.model.predict(X)

    def get_feature_importances(self):
        """Retrieve feature importances from the fitted model."""

        return self.model.feature_importances_
