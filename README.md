# Decision Tree Regression Tutorial & Template

A beginner-friendly, end-to-end example of training a **Decision Tree Regressor** (CART algorithm) on the scikit-learn **California Housing** dataset. The repository doubles as a template for future projects with clean modules, tests, Docker support, and a Jupyter notebook.

## What is Decision Tree Regression?
Decision trees split the feature space into regions by asking a sequence of questions ("is feature <= threshold?"). For regression, each leaf stores the average target value of the samples that fall into that region. Splits are chosen to minimize the **Mean Squared Error (MSE)** within each child node. A lower MSE means more homogeneous target values in the leaves.

### Key Hyperparameters
- **`criterion="squared_error"`**: Uses MSE to decide the best split at each node.
- **`max_depth`**: Maximum tree depth. Smaller values reduce overfitting by limiting how specific splits can become.
- **`min_samples_split`**: Minimum number of samples required to split an internal node. Higher values create smoother trees.
- **`min_samples_leaf`**: Minimum number of samples required to be at a leaf node. Increases stability of predictions.

### Pros
- Easy to interpret and visualize.
- Handles non-linear relationships and mixed feature scales.
- Minimal preprocessing: decision trees do not require feature scaling.

### Cons
- Prone to overfitting if the tree grows deep (high variance).
- Can create unstable boundaries—small data changes may change splits.

## Dataset
The California Housing dataset predicts median house values from eight numeric features (e.g., median income, average rooms). The dataset is downloaded automatically via scikit-learn.

## Project Structure
```
app/
  data.py           # Load the dataset
  preprocess.py     # Train/test split and optional scaling
  model.py          # DecisionTreeRegressor wrapper
  evaluate.py       # Regression metrics (MSE, MAE, RMSE, R²)
  visualize.py      # Prediction scatter + feature importance plots
  main.py           # End-to-end pipeline
notebooks/
  demo_decision_tree_regression.ipynb
examples/           # Saved SVG visualizations
tests/              # Lightweight pytest checks
```

## Running Locally
1. Create a virtual environment (optional but recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the pipeline:
   ```bash
   python app/main.py
   ```
4. Explore the notebook:
   ```bash
   jupyter notebook notebooks/demo_decision_tree_regression.ipynb
   ```

## Docker
Build and run with Docker:
```bash
docker build -t decision-tree-regression .
docker run --rm decision-tree-regression
```

## Tests
```bash
pytest
```

## Future Improvements
- Hyperparameter search with `GridSearchCV`.
- Cost-complexity pruning to reduce overfitting.
- Compare against ensemble methods such as Random Forests.

## License
This project is licensed under the MIT License. See `LICENSE` for details.
