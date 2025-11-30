"""Visualization helpers for decision tree regression outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set(style="whitegrid")


EXAMPLES_DIR = Path("examples")
EXAMPLES_DIR.mkdir(exist_ok=True)


def plot_predictions(y_true: Iterable[float], y_pred: Iterable[float], filename: str = "pred_vs_actual.svg") -> Path:
    """Create a scatter plot comparing true vs predicted values."""

    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.6)
    max_val = max(max(y_true), max(y_pred))
    min_val = min(min(y_true), min(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], ls="--", c="red", label="Ideal")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Decision Tree Regression: Predictions vs Actual")
    plt.legend()
    output_path = EXAMPLES_DIR / filename
    plt.tight_layout()
    plt.savefig(output_path, format="svg")
    plt.close()
    return output_path


def plot_feature_importances(importances, feature_names: Iterable[str], filename: str = "feature_importances.svg") -> Path:
    """Plot feature importances as a bar chart."""

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values(by="importance", ascending=False)

    plt.figure(figsize=(8, 6))
    sns.barplot(data=df, x="importance", y="feature", palette="Blues_d")
    plt.title("Decision Tree Feature Importances")
    plt.xlabel("Importance (higher = more influential)")
    plt.ylabel("Feature")
    output_path = EXAMPLES_DIR / filename
    plt.tight_layout()
    plt.savefig(output_path, format="svg")
    plt.close()
    return output_path
