"""End-to-end pipeline for training and evaluating a Decision Tree Regressor."""

from __future__ import annotations

from pprint import pprint

import pandas as pd

from app.data import load_california_housing
from app.evaluate import evaluate_regression
from app.model import DecisionTreeModel
from app.preprocess import split_data
from app.visualize import plot_feature_importances, plot_predictions


def run_pipeline() -> None:
    """Execute the full workflow: load, split, train, evaluate, visualize."""

    print("Loading California Housing dataset...")
    X, y = load_california_housing()
    print(f"Dataset shape: {X.shape}, Target shape: {y.shape}")

    print("\nSplitting data into train and test sets...")
    split, _ = split_data(X, y)

    print("\nTraining Decision Tree Regressor...")
    tree = DecisionTreeModel(
        criterion="squared_error",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
    )
    tree.fit(split.X_train, split.y_train)

    print("\nEvaluating model...")
    predictions = tree.predict(split.X_test)
    metrics = evaluate_regression(split.y_test, predictions)
    pprint(metrics)

    print("\nVisualizing results...")
    pred_path = plot_predictions(split.y_test, predictions)
    importance_path = plot_feature_importances(
        tree.get_feature_importances(), feature_names=split.X_train.columns
    )
    print(f"Saved prediction scatter to: {pred_path}")
    print(f"Saved feature importances to: {importance_path}")

    feature_importances = pd.Series(
        tree.get_feature_importances(), index=split.X_train.columns
    ).sort_values(ascending=False)
    print("\nTop 5 important features:")
    print(feature_importances.head())


if __name__ == "__main__":
    run_pipeline()
