from app.data import load_california_housing
from app.model import DecisionTreeModel
from app.preprocess import split_data


def test_model_fit_and_predict():
    X, y = load_california_housing(sample_size=300)
    split, _ = split_data(X, y, test_size=0.25)
    model = DecisionTreeModel(max_depth=5, min_samples_split=2, min_samples_leaf=1)
    model.fit(split.X_train, split.y_train)
    preds = model.predict(split.X_test)
    assert len(preds) == len(split.y_test)
    # Predictions should be finite numbers
    assert (preds == preds).all()
