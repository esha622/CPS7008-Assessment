
import json
import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    brier_score_loss
)

from ml_utils import (
    MODELS,
    OUTPUTS
)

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

model = joblib.load(
    MODELS / "churn_pipeline.joblib"
)


# Load the selected model settings

settings = joblib.load(
    MODELS / "settings.joblib"
)

prob = model.predict_proba(X_test)[:, 1]


pred = (
    prob >= settings["threshold"]
).astype(int)


metrics = {

    "selected_model": settings["model"],

    "threshold": settings["threshold"],

    "accuracy": accuracy_score(
        y_test, pred
    ),

    "balanced_accuracy": balanced_accuracy_score(
        y_test, pred
    ),

    "precision": precision_score(
        y_test, pred,
        zero_division=0
    ),

    "recall": recall_score(
        y_test, pred,
        zero_division=0
    ),

    "f1": f1_score(
        y_test, pred,
        zero_division=0
    ),

    "roc_auc": roc_auc_score(
        y_test, prob
    ),

    "average_precision": average_precision_score(
        y_test, prob
    ),

    "brier_score": brier_score_loss(
        y_test, prob
    )
}

with open(
    OUTPUTS / "final_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=2
    )

predictions = pd.DataFrame({

    "actual_churn": y_test.to_numpy(),

    "predicted_churn": pred,

    "churn_probability": prob
})

predictions.to_csv(
    OUTPUTS / "test_predictions.csv",
    index=False
)

cm = confusion_matrix(
    y_test,
    pred,
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    cm,
    display_labels=["Retained", "Churned"]
).plot(
    cmap="Blues",
    ax=ax
)

ax.set_title("Final Test Confusion Matrix")
ax.set_xlabel("Predicted Customer Status")
ax.set_ylabel("Actual Customer Status")

fig.tight_layout()

fig.savefig(
    OUTPUTS / "confusion_matrix.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

fpr, tpr, thresholds = roc_curve(
    y_test,
    prob
)

roc_auc = metrics["roc_auc"]

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    color="#2563EB",
    linewidth=2,
    label=f"{settings['model']} (AUC = {roc_auc:.3f})"
)


plt.plot(
    [0, 1],
    [0, 1],
    color="grey",
    linestyle="--",
    label="Random Classifier (AUC = 0.500)"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title(
    "ROC Curve - Customer Churn Prediction"
)

plt.xlim(0, 1)
plt.ylim(0, 1.02)

plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUTS / "roc_curve.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

precision, recall, pr_thresholds = precision_recall_curve(
    y_test,
    prob
)

average_precision = metrics["average_precision"]

# Calculate the proportion of churned customers

churn_rate = y_test.mean()

plt.figure(figsize=(8, 6))

plt.step(
    recall,
    precision,
    where="post",
    color="#0D9488",
    linewidth=2,
    label=f"Average Precision = {average_precision:.3f}"
)

# Baseline representing the observed churn rate

plt.axhline(
    y=churn_rate,
    color="grey",
    linestyle="--",
    label=f"Baseline = {churn_rate:.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title(
    "Precision-Recall Curve - Customer Churn Prediction"
)

plt.xlim(0, 1)
plt.ylim(0, 1.02)

plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUTS / "precision_recall_curve.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("FINAL TEST RESULTS")

print("Selected Model:", metrics["selected_model"])

print(f"Threshold: {metrics['threshold']:.2f}")

print(f"Accuracy: {metrics['accuracy']:.4f}")

print(
    f"Balanced Accuracy: "
    f"{metrics['balanced_accuracy']:.4f}"
)

print(f"Precision: {metrics['precision']:.4f}")

print(f"Recall: {metrics['recall']:.4f}")

print(f"F1 Score: {metrics['f1']:.4f}")

print(f"ROC-AUC Score: {metrics['roc_auc']:.4f}")

print(
    f"Average Precision: "
    f"{metrics['average_precision']:.4f}"
)

print(f"Brier Score: {metrics['brier_score']:.4f}")

print("CONFUSION MATRIX")

print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)
print("GENERATED OUTPUT FILES")

print("final_metrics.json")
print("test_predictions.csv")
print("confusion_matrix.png")
print("roc_curve.png")
print("precision_recall_curve.png")

print("\nEvaluation completed successfully.")