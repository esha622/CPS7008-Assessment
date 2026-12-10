import json
import joblib
import pandas as pd
import streamlit as st

from ml_utils import (
    OUTPUTS,
    MODELS,
    FEATURES,
    load_customers
)


st.set_page_config(
    page_title="PowerCo Churn Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ PowerCo Customer Churn Prediction")

st.caption(
    "CPS7008 educational demonstration. "
    "Predictions are not verified business decisions."
)

model_file = MODELS / "churn_pipeline.joblib"
settings_file = MODELS / "settings.joblib"

if not model_file.exists() or not settings_file.exists():

    st.warning(
        "No trained model found. "
        "Run preprocessing, model training "
        "and optimisation first."
    )

    st.stop()

@st.cache_resource
def load_model(model_version, settings_version):

    model = joblib.load(model_file)

    settings = joblib.load(settings_file)

    return model, settings


model, settings = load_model(
    model_file.stat().st_mtime_ns,
    settings_file.stat().st_mtime_ns
)

customers = load_customers()


# CREATE THREE DASHBOARD TABS

tab1, tab2, tab3 = st.tabs([
    "Overview",
    "Predict Customers",
    "Model Results"
])

with tab1:

    st.subheader("Customer Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        f"{len(customers):,}"
    )

    col2.metric(
        "Churned Customers",
        f"{int(customers['churn'].sum()):,}"
    )

    col3.metric(
        "Observed Churn Rate",
        f"{customers['churn'].mean():.1%}"
    )

    st.divider()

    st.subheader("Churn Distribution")

    churn_counts = customers[
        "churn"
    ].value_counts().sort_index()

    churn_counts = churn_counts.rename(
        index={
            0: "Retained Customers",
            1: "Churned Customers"
        }
    )

    st.bar_chart(churn_counts)

    st.info(
        "The customer dataset is imbalanced. "
        "Accuracy alone cannot determine "
        "whether churners are detected well."
    )

with tab2:

    st.subheader("Predict Customer Churn Risk")

    st.write(
        "Select an existing customer or "
        "upload a CSV containing the model features."
    )

    uploaded = st.file_uploader(
        "Upload customer CSV",
        type="csv"
    )

    if uploaded is not None:

        try:

            new_data = pd.read_csv(uploaded)

            missing = [
                column
                for column in FEATURES
                if column not in new_data.columns
            ]

            if missing:

                st.error(
                    "Missing columns: "
                    + ", ".join(missing)
                )

            else:

                if st.button("Predict Uploaded Customers"):

                    probabilities = model.predict_proba(
                        new_data[FEATURES]
                    )[:, 1]

                    results = new_data.copy()

                    results["churn_probability"] = (
                        probabilities
                    )

                    results["at_risk"] = (
                        probabilities >= settings["threshold"]
                    ).astype(int)

                    st.success(
                        "Customer predictions completed."
                    )

                    st.dataframe(
                        results.head(100)
                    )

                    st.download_button(
                        "Download Predictions",
                        data=results.to_csv(index=False),
                        file_name="powerco_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(
                f"Could not process the CSV: {error}"
            )

    else:

        customer_number = st.number_input(
            "Select Customer Row",
            min_value=0,
            max_value=len(customers) - 1,
            value=0,
            step=1
        )

        if st.button("Predict Customer"):

            customer = customers.iloc[
                [int(customer_number)]
            ][FEATURES]

            probability = float(
                model.predict_proba(customer)[0, 1]
            )

            st.metric(
                "Predicted Churn Probability",
                f"{probability:.1%}"
            )

            if probability >= settings["threshold"]:

                st.warning(
                    "Customer flagged as at risk"
                )

            else:

                st.success(
                    "Customer not flagged"
                )

            st.caption(
                "Validation threshold: "
                f"{settings['threshold']:.2f}"
            )

            st.subheader("Customer Information")

            st.dataframe(
                customer.T.astype(str)
            )


# MODEL EVALUATION

with tab3:

    st.subheader("Model Evaluation Results")

    metrics_file = OUTPUTS / "final_metrics.json"

    if metrics_file.exists():

        with open(metrics_file, encoding="utf-8") as file:
            metrics = json.load(file)

        st.write(
            f"**Selected Model:** {metrics['selected_model']}"
        )

        st.caption(
            f"Classification Threshold: {metrics['threshold']:.2f}"
        )

        # Main performance metrics

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        col2.metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}")
        col3.metric("Precision", f"{metrics['precision']:.2%}")
        col4.metric("Recall", f"{metrics['recall']:.2%}")

        col5, col6, col7, col8 = st.columns(4)

        col5.metric("F1 Score", f"{metrics['f1']:.3f}")
        col6.metric("Balanced Accuracy", f"{metrics['balanced_accuracy']:.2%}")
        col7.metric("Average Precision", f"{metrics['average_precision']:.3f}")
        col8.metric("Brier Score", f"{metrics['brier_score']:.3f}")

        with st.expander("View Detailed Evaluation Metrics"):
            st.json(metrics)

    else:

        st.info("Run model-evaluation.py first.")

    st.divider()

    # ROC-AUC AND PRECISION-RECALL CURVES

    st.subheader("Model Evaluation Curves")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**ROC-AUC Curve**")

        roc_image = OUTPUTS / "roc_curve.png"

        if roc_image.exists():

            st.image(
                str(roc_image),
                use_container_width=True
            )

        else:

            st.warning("ROC curve not found.")

    with col2:

        st.markdown("**Precision-Recall Curve**")

        pr_image = OUTPUTS / "precision_recall_curve.png"

        if pr_image.exists():

            st.image(
                str(pr_image),
                use_container_width=True
            )

        else:

            st.warning("Precision-Recall curve not found.")

    st.divider()

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    confusion_image = OUTPUTS / "confusion_matrix.png"

    if confusion_image.exists():

        st.image(str(confusion_image), width=550)

    st.divider()

    # MODEL COMPARISON

    st.subheader("Cross-Validation Model Comparison")

    comparison_file = OUTPUTS / "model_comparison.csv"

    if comparison_file.exists():

        comparison = pd.read_csv(comparison_file)

        st.dataframe(comparison, use_container_width=True)

        st.markdown("**ROC-AUC and Average Precision**")

        st.bar_chart(
            comparison.set_index("model")[
                ["roc_auc", "average_precision"]
            ]
        )

        st.markdown("**Precision, Recall and F1 Score**")

        st.bar_chart(
            comparison.set_index("model")[
                ["precision", "recall", "f1"]
            ]
        )

        if len(comparison) < 6:

            st.warning(
                "Run model-training.py without --quick "
                "to compare all six model types."
            )

    st.divider()

    # FEATURE IMPORTANCE

    st.subheader("Feature Importance")

    importance_file = OUTPUTS / "feature_importance.csv"

    if importance_file.exists():

        importance = pd.read_csv(importance_file)

        top_features = importance.sort_values(
            "importance_mean",
            ascending=False
        ).head(10)

        st.bar_chart(
            top_features.set_index("feature")[
                "importance_mean"
            ]
        )

        st.dataframe(top_features)

        st.caption(
            "Feature importance represents predictive "
            "contribution, not causation."
        )

    st.divider()

    # THRESHOLD ANALYSIS

    st.subheader("Classification Threshold Analysis")

    threshold_file = OUTPUTS / "validation_thresholds.csv"

    if threshold_file.exists():

        threshold_data = pd.read_csv(threshold_file)

        st.line_chart(
            threshold_data.set_index("threshold")[
                ["precision", "recall", "f1"]
            ]
        )

        st.metric(
            "Selected Threshold",
            f"{settings['threshold']:.2f}"
        )

    st.divider()

    # HISTORICAL PRICING ANALYSIS

    st.subheader("Historical Pricing Analysis")

    price_file = OUTPUTS / "price_comparison_retrospective.csv"

    if price_file.exists():

        price_results = pd.read_csv(price_file)

        st.dataframe(price_results)

        price_metrics = ["average_precision_mean"]

        if "roc_auc_mean" in price_results.columns:

            price_metrics.append("roc_auc_mean")

        st.bar_chart(
            price_results.set_index("feature_set")[
                price_metrics
            ]
        )

        st.caption(
            "Retrospective pricing comparison. "
            "The results do not establish causation."
        )

    else:

        st.info(
            "Run price-comparison.py to generate pricing results."
        )

    st.divider()

    # CUSTOMER SEGMENT EVALUATION

    st.subheader("Customer Segment Evaluation")

    segment_file = OUTPUTS / "segment_metrics.csv"

    if segment_file.exists():

        segment_results = pd.read_csv(segment_file)

        st.dataframe(segment_results)

        st.bar_chart(
            segment_results.set_index("has_gas")[
                ["actual_churn_rate", "recall", "precision"]
            ]
        )

st.divider()

st.caption(
    "This is a retrospective coursework demonstration. "
    "Prediction-time data availability has not been "
    "fully established for operational deployment."
)
