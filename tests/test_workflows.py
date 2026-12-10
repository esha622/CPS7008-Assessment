
import sys
import json
import joblib
import pytest
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Project folder location

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from ml_utils import MODELS, OUTPUTS, load_customers


# Load customer dataset

@pytest.fixture(scope="module")
def customers():
    return load_customers()


# Load saved data partitions

@pytest.fixture(scope="module")
def split_data():

    return joblib.load(
        MODELS / "split_data.joblib"
    )


# Load trained model

@pytest.fixture(scope="module")
def trained_model():

    return joblib.load(
        MODELS / "churn_pipeline.joblib"
    )


# Load model settings

@pytest.fixture(scope="module")
def settings():

    return joblib.load(
        MODELS / "settings.joblib"
    )


# Test 1: Customer dataset loading

def test_customer_dataset_loading(customers):

    assert isinstance(customers, pd.DataFrame)

    assert not customers.empty

    assert "id" in customers.columns

    assert "churn" in customers.columns


# Test 2: Customer identifiers

def test_customer_identifiers(customers):

    assert customers["id"].notna().all()

    assert customers["id"].is_unique


# Test 3: Binary target variable

def test_binary_target(customers):

    assert customers["churn"].notna().all()

    assert set(customers["churn"].unique()) == {0, 1}


# Test 4: Data partitioning

def test_data_partitioning(customers, split_data):

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data

    total = (
        len(X_train)
        + len(X_val)
        + len(X_test)
    )

    assert total == len(customers)

    assert abs(len(X_train) / total - 0.60) < 0.01

    assert abs(len(X_val) / total - 0.20) < 0.01

    assert abs(len(X_test) / total - 0.20) < 0.01


# Test 5: Feature and target alignment

def test_feature_target_alignment(split_data):

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data

    assert len(X_train) == len(y_train)

    assert len(X_val) == len(y_val)

    assert len(X_test) == len(y_test)

    assert X_train.index.equals(y_train.index)

    assert X_val.index.equals(y_val.index)

    assert X_test.index.equals(y_test.index)


# Test 6: Data leakage prevention

def test_target_excluded_from_features(split_data):

    X_train, X_val, X_test, _, _, _ = split_data

    for dataset in [X_train, X_val, X_test]:

        assert "churn" not in dataset.columns

        assert "id" not in dataset.columns


# Test 7: Independent data partitions

def test_independent_data_partitions(split_data):

    X_train, X_val, X_test, _, _, _ = split_data

    train_index = set(X_train.index)

    val_index = set(X_val.index)

    test_index = set(X_test.index)

    assert train_index.isdisjoint(val_index)

    assert train_index.isdisjoint(test_index)

    assert val_index.isdisjoint(test_index)


# Test 8: Trained model loading

def test_trained_model_loading(trained_model):

    assert trained_model is not None

    assert hasattr(trained_model, "predict")

    assert hasattr(trained_model, "predict_proba")


# Test 9: Prediction probabilities

def test_prediction_probabilities(
    trained_model,
    split_data
):

    _, _, X_test, _, _, _ = split_data

    sample = X_test.head(10)

    probabilities = trained_model.predict_proba(
        sample
    )

    assert probabilities.shape == (len(sample), 2)

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    assert np.allclose(
        probabilities.sum(axis=1),
        1
    )


# Test 10: Saved threshold

def test_classification_threshold(settings):

    assert "model" in settings

    assert "threshold" in settings

    threshold = float(settings["threshold"])

    assert 0 <= threshold <= 1


# Test 11: Binary classification predictions

def test_binary_predictions(
    trained_model,
    settings,
    split_data
):

    _, _, X_test, _, _, _ = split_data

    probabilities = trained_model.predict_proba(
        X_test.head(10)
    )[:, 1]

    threshold = float(settings["threshold"])

    predictions = (
        probabilities >= threshold
    ).astype(int)

    assert len(predictions) == 10

    assert set(predictions).issubset({0, 1})


# Test 12: Optimisation results for all models

def test_model_optimisation_results():

    file = (
        OUTPUTS
        / "appendix_d_model_configurations.csv"
    )

    assert file.exists(), (
        "Run model-optimisation.py first."
    )

    results = pd.read_csv(file)

    expected_models = {

        "Logistic Regression",

        "Decision Tree",

        "Random Forest",

        "KNN",

        "SVM"
    }

    assert set(results["Model"]) == expected_models

    assert len(results) == 5

    assert results["Best Parameters"].notna().all()

    scores = results["Best Cross-Validation AP"]

    assert scores.notna().all()

    assert scores.between(0, 1).all()


# Test 13: Saved evaluation predictions

def test_saved_evaluation_predictions(
    trained_model,
    settings,
    split_data
):

    file = OUTPUTS / "test_predictions.csv"

    assert file.exists(), (
        "Run model-evaluation.py first."
    )

    results = pd.read_csv(file)

    _, _, X_test, _, _, y_test = split_data

    probabilities = trained_model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= float(settings["threshold"])
    ).astype(int)

    assert len(results) == len(X_test)

    assert np.array_equal(
        results["actual_churn"].to_numpy(),
        np.asarray(y_test)
    )

    assert np.array_equal(
        results["predicted_churn"].to_numpy(),
        predictions
    )

    assert np.allclose(
        results["churn_probability"].to_numpy(),
        probabilities
    )


# Test 14: Evaluation metric consistency

def test_evaluation_metrics():

    predictions = pd.read_csv(
        OUTPUTS / "test_predictions.csv"
    )

    with open(
        OUTPUTS / "final_metrics.json",
        "r"
    ) as file:

        metrics = json.load(file)

    actual = predictions["actual_churn"]

    predicted = predictions["predicted_churn"]

    calculated_metrics = {

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision": precision_score(
            actual, predicted, zero_division=0
        ),

        "recall": recall_score(
            actual, predicted, zero_division=0
        ),

        "f1": f1_score(
            actual, predicted, zero_division=0
        )
    }

    # Support common F1 metric names

    if "f1" not in metrics and "f1_score" in metrics:

        metrics["f1"] = metrics["f1_score"]

    for name, value in calculated_metrics.items():

        assert name in metrics

        assert np.isclose(
            metrics[name],
            value,
            atol=0.0001
        )