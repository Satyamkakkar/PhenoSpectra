from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spectraflow.modeling import (
    infer_modeling_task_type,
    run_modeling_experiment,
    save_modeling_outputs,
)
from ui.helpers import (
    dataframe_to_csv_bytes,
    require_session_keys,
)
from ui.theme import apply_theme, page_header

st.set_page_config(
    page_title="Modeling Studio",
    page_icon="",
    layout="wide",
)

apply_theme()

page_header(
    title="Modeling Studio",
    subtitle=(
        "Train classification or regression models using the prepared modeling dataset. "
        "Use all features or selected top-ranked features from Feature Selection."
    ),
)

st.markdown(
    "Configure the target, feature set, model family, and evaluation settings before training."
)
st.divider()

require_session_keys(
    required_keys=[
        "modeling_dataset_df",
        "modeling_target_columns",
        "modeling_output_path",
    ],
    message="Create a modeling dataset in Label Manager first.",
)

modeling_df = st.session_state["modeling_dataset_df"]
available_targets = st.session_state["modeling_target_columns"]
modeling_output_path = Path(st.session_state["modeling_output_path"])
modeling_output_dir = modeling_output_path.parent / "modeling_outputs"

# ---------------------------------------------------------------------
# 1. DATASET SUMMARY
# ---------------------------------------------------------------------

st.header("1. Modeling Dataset Summary")

summary_col1, summary_col2, summary_col3 = st.columns(3)

summary_col1.metric("Rows", modeling_df.shape[0])
summary_col2.metric("Columns", modeling_df.shape[1])
summary_col3.metric("Targets", len(available_targets))

feature_source = st.session_state.get("modeling_feature_source", "unknown")

st.markdown(f"Feature source: `{feature_source}`")

with st.expander("Show modeling dataset details", expanded=False):
    st.code(
        f"Modeling dataset:\n{modeling_output_path}",
        language="text",
    )

    st.dataframe(
        modeling_df.head(),
        use_container_width=True,
    )

st.divider()

# ---------------------------------------------------------------------
# 2. TARGET AND TASK
# ---------------------------------------------------------------------

st.header("2. Target and Task Type")

target_col1, target_col2, target_col3 = st.columns(3)

with target_col1:
    model_target = st.selectbox(
        "Target column",
        options=available_targets,
    )

inferred_task = infer_modeling_task_type(modeling_df[model_target])

with target_col2:
    model_task_type = st.selectbox(
        "Task type",
        options=["auto", "classification", "regression"],
        index=0,
        help="Auto uses target type and number of unique values.",
    )

resolved_task_type = inferred_task if model_task_type == "auto" else model_task_type

with target_col3:
    st.metric("Resolved task", resolved_task_type)

target_summary_df = (
    modeling_df[model_target]
    .value_counts(dropna=False)
    .reset_index()
)

target_summary_df.columns = [model_target, "count"]

with st.expander("Show target values / class counts"):
    st.dataframe(target_summary_df, use_container_width=True)

if target_summary_df.shape[0] <= 1:
    st.error(
        "This target has only one unique value. Modeling will not be meaningful."
    )

st.divider()

# ---------------------------------------------------------------------
# 3. FEATURE USE OPTION
# ---------------------------------------------------------------------

st.header("3. Feature Set for Modeling")

feature_mode_options = ["Use all features from modeling dataset"]

if "feature_ranking_df" in st.session_state:
    feature_mode_options.append("Use top features from Feature Selection")

feature_mode = st.radio(
    "Choose feature mode",
    options=feature_mode_options,
    horizontal=True,
)

top_feature_columns = None

if feature_mode == "Use top features from Feature Selection":
    ranking_df = st.session_state["feature_ranking_df"]
    ranking_report = st.session_state.get("feature_ranking_report", {})
    ranking_target = ranking_report.get("target_column", "unknown")

    if ranking_target != model_target:
        st.warning(
            f"The feature ranking was created for `{ranking_target}`, "
            f"but the current modeling target is `{model_target}`."
        )

    top_k_features = st.number_input(
        "Number of top ranked features to use",
        min_value=1,
        max_value=int(len(ranking_df)),
        value=min(30, int(len(ranking_df))),
        step=1,
    )

    top_feature_columns = (
        ranking_df["feature"]
        .head(int(top_k_features))
        .tolist()
    )

    st.write(f"Using top {len(top_feature_columns)} ranked features.")

    with st.expander("Show selected top features"):
        st.dataframe(
            ranking_df.head(int(top_k_features)),
            use_container_width=True,
        )

else:
    st.info("Using all numeric feature columns from the modeling dataset.")

st.divider()

# ---------------------------------------------------------------------
# 4. MODEL SETTINGS
# ---------------------------------------------------------------------

st.header("4. Model Settings")

if resolved_task_type == "classification":
    model_options = [
        "Logistic Regression",
        "SVM RBF",
        "Random Forest",
        "kNN",
    ]
    default_models = [
        "Logistic Regression",
        "Random Forest",
        "SVM RBF",
    ]
else:
    model_options = [
        "Ridge Regression",
        "Random Forest Regressor",
        "SVR RBF",
        "PLS Regression",
    ]
    default_models = [
        "Ridge Regression",
        "Random Forest Regressor",
        "PLS Regression",
    ]

selected_models = st.multiselect(
    "Models to train",
    options=model_options,
    default=default_models,
)

setting_col1, setting_col2, setting_col3 = st.columns(3)

with setting_col1:
    test_size = st.slider(
        "Test size",
        min_value=0.10,
        max_value=0.50,
        value=0.25,
        step=0.05,
    )

with setting_col2:
    cv_folds = st.number_input(
        "Cross-validation folds",
        min_value=0,
        max_value=10,
        value=5,
        step=1,
        help="Use 0 or 1 to disable cross-validation.",
    )

with setting_col3:
    random_state = st.number_input(
        "Random state",
        min_value=0,
        max_value=9999,
        value=42,
        step=1,
    )

if resolved_task_type == "regression":
    pls_components = st.slider(
        "PLS components",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
    )
else:
    pls_components = 5

st.info(
    "For very small datasets, the app may skip holdout testing or cross-validation. "
    "Training-data metrics are useful for software testing, not final scientific claims."
)

st.divider()

# ---------------------------------------------------------------------
# 5. RUN MODELING
# ---------------------------------------------------------------------

run_modeling = st.button("Train baseline models", type="primary")

if run_modeling:
    if len(selected_models) == 0:
        st.warning("Select at least one model.")
    else:
        try:
            with st.spinner("Training baseline models..."):
                modeling_result = run_modeling_experiment(
                    df=modeling_df,
                    target_column=model_target,
                    task_type=model_task_type,
                    model_names=selected_models,
                    test_size=float(test_size),
                    cv_folds=int(cv_folds),
                    random_state=int(random_state),
                    target_columns_to_exclude=available_targets,
                    top_feature_columns=top_feature_columns,
                    pls_components=int(pls_components),
                )

                saved_paths = save_modeling_outputs(
                    comparison_df=modeling_result["comparison_df"],
                    predictions_df=modeling_result["predictions_df"],
                    confusion_df=modeling_result["confusion_df"],
                    output_dir=modeling_output_dir,
                    target_column=model_target,
                )

                st.session_state["modeling_result"] = modeling_result
                st.session_state["modeling_saved_paths"] = saved_paths
                st.session_state["modeling_completed"] = True

            st.success("Modeling completed.")

        except Exception as error:
            st.error("Modeling failed.")
            st.exception(error)

# ---------------------------------------------------------------------
# 6. RESULTS
# ---------------------------------------------------------------------

if "modeling_result" in st.session_state:
    modeling_result = st.session_state["modeling_result"]
    saved_paths = st.session_state["modeling_saved_paths"]

    report = modeling_result["report"]
    comparison_df = modeling_result["comparison_df"]
    predictions_df = modeling_result["predictions_df"]
    confusion_df = modeling_result["confusion_df"]

    st.divider()
    st.header("5. Modeling Results")

    result_col1, result_col2, result_col3, result_col4 = st.columns(4)

    result_col1.metric("Best model", report["best_model_name"])
    result_col2.metric("Task", report["task_type"])
    result_col3.metric("Samples used", report["n_samples_used"])
    result_col4.metric("Features used", report["n_features_used"])

    st.markdown(f"Evaluation mode: `{report['evaluation_mode']}`")

    if len(report["warnings"]) > 0:
        with st.expander("Show modeling warnings", expanded=False):
            for warning in report["warnings"]:
                st.warning(warning)

    (
        overview_tab,
        comparison_tab,
        predictions_tab,
        diagnostic_tab,
        download_tab,
        location_tab,
    ) = st.tabs(
        [
            "Overview",
            "Model comparison",
            "Predictions",
            "Diagnostics",
            "Download files",
            "File locations",
        ]
    )

    with overview_tab:
        st.markdown(
            """
            Modeling is complete. Review model comparison, predictions, and diagnostic plots
            using the tabs above.
            """
        )

        if report["task_type"] == "classification":
            key_metrics = [
                col for col in ["accuracy", "balanced_accuracy", "f1_weighted"]
                if col in comparison_df.columns
            ]
        else:
            key_metrics = [
                col for col in ["r2", "rmse", "mae"]
                if col in comparison_df.columns
            ]

        if len(key_metrics) > 0:
            overview_df = comparison_df[["model"] + key_metrics].copy()
            st.dataframe(
                overview_df,
                use_container_width=True,
            )

        st.page_link(
            "pages/08_Results_and_Downloads.py",
            label="Next: Results and Downloads",
        )

    with comparison_tab:
        st.markdown("Compare trained models and visualize selected performance metrics.")

        with st.expander("Show model comparison table", expanded=True):
            st.dataframe(
                comparison_df,
                use_container_width=True,
            )

        if report["task_type"] == "classification":
            score_cols = [
                col for col in comparison_df.columns
                if col in ["accuracy", "balanced_accuracy", "f1_weighted", "cv_f1_weighted_mean"]
            ]
        else:
            score_cols = [
                col for col in comparison_df.columns
                if col in ["r2", "rmse", "mae", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean"]
            ]

        if len(score_cols) > 0:
            if report["task_type"] == "classification" and "f1_weighted" in score_cols:
                default_score_index = score_cols.index("f1_weighted")
            elif report["task_type"] == "regression" and "r2" in score_cols:
                default_score_index = score_cols.index("r2")
            else:
                default_score_index = 0

            score_col = st.selectbox(
                "Metric to visualize",
                options=score_cols,
                index=default_score_index,
                key="modeling_score_column_clean",
            )

            fig_compare = px.bar(
                comparison_df,
                x="model",
                y=score_col,
                title=f"Model comparison by {score_col}",
            )

            fig_compare.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig_compare, use_container_width=True)

    with predictions_tab:
        st.markdown("Preview model predictions only when needed.")

        st.dataframe(
            predictions_df.head(50),
            use_container_width=True,
        )

        with st.expander("Show full predictions table", expanded=False):
            st.dataframe(
                predictions_df,
                use_container_width=True,
            )

    with diagnostic_tab:
        if report["task_type"] == "classification" and confusion_df is not None:
            st.subheader("Confusion Matrix")

            with st.expander("Show confusion matrix table", expanded=False):
                st.dataframe(
                    confusion_df,
                    use_container_width=True,
                )

            fig_cm = px.imshow(
                confusion_df,
                text_auto=True,
                title=f"Confusion Matrix — {report['best_model_name']}",
            )

            fig_cm.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig_cm, use_container_width=True)

        elif report["task_type"] == "regression":
            st.subheader("Actual vs Predicted")

            fig_reg = px.scatter(
                predictions_df,
                x="actual",
                y="predicted",
                hover_data=["sample_id"],
                title=f"Actual vs Predicted — {report['best_model_name']}",
            )

            min_val = min(
                predictions_df["actual"].min(),
                predictions_df["predicted"].min(),
            )
            max_val = max(
                predictions_df["actual"].max(),
                predictions_df["predicted"].max(),
            )

            fig_reg.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode="lines",
                    name="Ideal prediction",
                )
            )

            fig_reg.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig_reg, use_container_width=True)

        else:
            st.info("No diagnostic plot is available for this modeling run.")

    with download_tab:
        st.markdown("Download the main modeling output files.")

        dl_col1, dl_col2, dl_col3 = st.columns(3)

        with dl_col1:
            st.download_button(
                label="Download model comparison",
                data=dataframe_to_csv_bytes(comparison_df),
                file_name=Path(saved_paths["comparison_path"]).name,
                mime="text/csv",
                key="download_model_comparison_clean",
            )

        with dl_col2:
            st.download_button(
                label="Download predictions",
                data=dataframe_to_csv_bytes(predictions_df),
                file_name=Path(saved_paths["predictions_path"]).name,
                mime="text/csv",
                key="download_predictions_clean",
            )

        with dl_col3:
            if saved_paths.get("confusion_path") is not None and confusion_df is not None:
                st.download_button(
                    label="Download confusion matrix",
                    data=dataframe_to_csv_bytes(confusion_df),
                    file_name=Path(saved_paths["confusion_path"]).name,
                    mime="text/csv",
                    key="download_confusion_matrix_clean",
                )

    with location_tab:
        st.markdown("Internal output locations for this modeling run.")

        st.code(
            f"Model comparison:\n{saved_paths['comparison_path']}",
            language="text",
        )

        st.code(
            f"Predictions:\n{saved_paths['predictions_path']}",
            language="text",
        )

        if saved_paths.get("confusion_path") is not None:
            st.code(
                f"Confusion matrix:\n{saved_paths['confusion_path']}",
                language="text",
            )
st.divider()

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/06_Feature_Selection.py",
        label="Back: Feature Selection",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/08_Results_and_Downloads.py",
        label="Next: Results and Downloads",
        icon="➡️",
    )