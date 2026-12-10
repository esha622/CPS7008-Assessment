import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from ml_utils import MODELS, OUTPUTS


OUTPUTS.mkdir(parents=True, exist_ok=True)

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test
) = joblib.load(
    MODELS / "split_data.joblib"
)


# 3. Load the final trained model

model = joblib.load(
    MODELS / "churn_pipeline.joblib"
)


# 4. Load model settings

settings = joblib.load(
    MODELS / "settings.joblib"
)

model_name = settings["model"]

threshold = float(settings["threshold"])


print("\nMODEL EVALUATION - UPDATED VERSION")

print("Selected model:", model_name)

print("Classification threshold:", threshold)

print("Test records:", len(X_test))

print("Output folder:", OUTPUTS.resolve())


probabilities = model.predict_proba(
    X_test
)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

metrics = {

    "model": model_name,

    "threshold": threshold,

    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),

    "balanced_accuracy": float(
        balanced_accuracy_score(
            y_test,
            predictions
        )
    ),

    "precision": float(
        precision_score(
            y_test,
            predictions,
            zero_division=0
        )
    ),

    "recall": float(
        recall_score(
            y_test,
            predictions,
            zero_division=0
        )
    ),

    "f1": float(
        f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(
            y_test,
            probabilities
        )
    ),

    "average_precision": float(
        average_precision_score(
            y_test,
            probabilities
        )
    ),

    "brier_score": float(
        brier_score_loss(
            y_test,
            probabilities
        )
    )
}

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = matrix.ravel()

metrics["true_negatives"] = int(tn)

metrics["false_positives"] = int(fp)

metrics["false_negatives"] = int(fn)

metrics["true_positives"] = int(tp)


with open(
    OUTPUTS / "final_metrics.json",
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

prediction_results = pd.DataFrame({

    "actual_churn": np.asarray(y_test),

    "predicted_churn": predictions,

    "churn_probability": probabilities

})

prediction_results.to_csv(
    OUTPUTS / "test_predictions.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Retained", "Churned"]
)

display.plot(
    ax=ax,
    cmap="Blues",
    colorbar=False
)

ax.set_title(
    f"{model_name} - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    OUTPUTS / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 12. Generate ROC curve

fpr, tpr, _ = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {metrics['roc_auc']:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title(f"{model_name} - ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUTS / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


precision_values, recall_values, _ = (
    precision_recall_curve(
        y_test,
        probabilities
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall_values,
    precision_values,
    label=(
        "Average Precision = "
        f"{metrics['average_precision']:.4f}"
    )
)

plt.axhline(
    y=float(np.mean(y_test)),
    linestyle="--",
    label="Churn prevalence"
)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title(
    f"{model_name} - Precision Recall Curve"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUTS / "precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

segment_results = []

if "has_gas" in X_test.columns:

    gas_groups = X_test["has_gas"].to_numpy()

    actual = np.asarray(y_test)

    for group in np.unique(gas_groups):

        mask = gas_groups == group

        group_actual = actual[mask]

        group_predictions = predictions[mask]

        group_matrix = confusion_matrix(
            group_actual,
            group_predictions,
            labels=[0, 1]
        )

        group_tn, group_fp, group_fn, group_tp = (
            group_matrix.ravel()
        )

        negatives = group_fp + group_tn

        false_positive_rate = (
            group_fp / negatives
            if negatives > 0 else np.nan
        )

        segment_results.append({

            "has_gas": group,

            "count": int(mask.sum()),

            "actual_churn_rate":
                float(group_actual.mean()),

            "recall": recall_score(
                group_actual,
                group_predictions,
                zero_division=0
            ),

            "precision": precision_score(
                group_actual,
                group_predictions,
                zero_division=0
            ),

            "false_positive_rate":
                false_positive_rate
        })

    segment_table = pd.DataFrame(
        segment_results
    )

    segment_table.to_csv(
        OUTPUTS / "segment_metrics.csv",
        index=False
    )

    print("\nCUSTOMER SEGMENT RESULTS")

    print(
        segment_table.round(4).to_string(
            index=False
        )
    )


# 15. Verify saved predictions

saved_results = pd.read_csv(
    OUTPUTS / "test_predictions.csv"
)

assert np.array_equal(
    saved_results["actual_churn"].to_numpy(),
    np.asarray(y_test)
)

assert np.array_equal(
    saved_results["predicted_churn"].to_numpy(),
    predictions
)

assert np.allclose(
    saved_results["churn_probability"].to_numpy(),
    probabilities
)

print("\nPrediction consistency check: PASSED")

print("FINAL TEST RESULTS")

print("Selected Model:", model_name)

print("Threshold:", threshold)

print(f"Accuracy: {metrics['accuracy']:.4f}")

print(
    f"Balanced Accuracy: "
    f"{metrics['balanced_accuracy']:.4f}"
)

print(f"Precision: {metrics['precision']:.4f}")

print(f"Recall: {metrics['recall']:.4f}")

print(f"F1 Score: {metrics['f1']:.4f}")

print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

print(
    f"Average Precision: "
    f"{metrics['average_precision']:.4f}"
)

print(
    f"Brier Score: "
    f"{metrics['brier_score']:.4f}"
)

print("\nCONFUSION MATRIX")

print(matrix)

print("\nTrue Negatives:", tn)

print("False Positives:", fp)

print("False Negatives:", fn)

print("True Positives:", tp)


# 17. Display generated files

print("\nGENERATED OUTPUT FILES")

print("final_metrics.json")

print("test_predictions.csv")

print("confusion_matrix.png")

print("roc_curve.png")

print("precision_recall_curve.png")

if segment_results:

    print("segment_metrics.csv")

print("\nEvaluation completed successfully.")