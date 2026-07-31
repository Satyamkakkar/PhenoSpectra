from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spectraflow.modeling import (
    infer_modeling_task_type,
    infer_numeric_feature_columns,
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
        "Train classification or regression models using leak-free evaluation. "
        "Feature selection, when enabled, is fitted only on training data."
    ),
)

st.markdown(
    "Configure the target, feature strategy, model family, and evaluation settings before training."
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

with st.expander("Show target values / class counts", expanded=False):
    st.dataframe(target_summary_df, use_container_width=True)

if target_summary_df.shape[0] <= 1:
    st.error(
        "This target has only one unique value. Modeling will not be meaningful."
    )

st.divider()


# ---------------------------------------------------------------------
# 3. FEATURE STRATEGY
# ---------------------------------------------------------------------

st.header("3. Feature Strategy")

candidate_feature_columns = infer_numeric_feature_columns(
    df=modeling_df,
    target_columns_to_exclude=available_targets,
)

candidate_feature_count = len(candidate_feature_columns)

if candidate_feature_count == 0:
    st.error("No numeric candidate feature columns were found for modeling.")
    st.stop()

strategy_col1, strategy_col2 = st.columns(2)

with strategy_col1:
    st.metric("Candidate numeric features", candidate_feature_count)

with strategy_col2:
    st.metric("Feature-selection safety", "Leak-free")

feature_strategy = st.radio(
    "Choose how features should be used for final model evaluation",
    options=[
        "Training-only supervised feature selection",
        "No supervised feature selection",
    ],
    index=0,
    horizontal=True,
)

training_feature_selection = feature_strategy == "Training-only supervised feature selection"
feature_selection_method = "auto"
top_k_features_for_modeling = None

if training_feature_selection:
    if resolved_task_type == "classification":
        method_options = [
            "auto",
            "anova",
            "mutual_info",
        ]
    else:
        method_options = [
            "auto",
            "f_regression",
            "mutual_info",
        ]

    feature_strategy_col1, feature_strategy_col2 = st.columns(2)

    with feature_strategy_col1:
        feature_selection_method = st.selectbox(
            "Training-only feature selection method",
            options=method_options,
            index=0,
            help=(
                "The selector is fitted only on training data. "
                "During cross-validation, feature selection is performed inside each fold."
            ),
        )

    with feature_strategy_col2:
        top_k_features_for_modeling = st.number_input(
            "Top K features for modeling",
            min_value=1,
            max_value=max(1, candidate_feature_count),
            value=min(30, max(1, candidate_feature_count)),
            step=1,
        )

    st.success(
        "Leak-free mode enabled: supervised feature selection will be fitted only on training data. "
        "The holdout test set will remain untouched until final evaluation."
    )

    if "feature_ranking_df" in st.session_state:
        with st.expander(
            "Show exploratory ranking from Feature Selection page",
            expanded=False,
        ):
            st.markdown(
                """
                This ranking is shown only for interpretation.  
                It is **not** used for final model evaluation on this page.
                """
            )
            st.dataframe(
                st.session_state["feature_ranking_df"].head(30),
                use_container_width=True,
            )

else:
    st.info(
        "No supervised feature selection will be performed. "
        "The model will use all numeric candidate feature columns. "
        "This is still a valid baseline because target labels are not used to choose features before splitting."
    )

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
    "Holdout metrics are calculated only on the holdout test set when holdout testing is possible. "
    "Cross-validation is performed on the training set only. "
    "For very small datasets, the app may fall back to training-data metrics for software testing."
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
                    top_feature_columns=None,
                    pls_components=int(pls_components),
                    training_feature_selection=bool(training_feature_selection),
                    feature_selection_method=feature_selection_method,
                    top_k_features=(
                        int(top_k_features_for_modeling)
                        if top_k_features_for_modeling is not None
                        else None
                    ),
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
    st.markdown(
        f"Feature selection mode: `{report.get('feature_selection_mode', 'none')}`"
    )

    if report.get("feature_selection_mode") == "training_only":
        st.markdown(
            f"Feature selection method: `{report.get('feature_selection_method', 'auto')}`"
        )
        st.markdown(
            f"Top K features: `{report.get('top_k_features', 'unknown')}`"
        )

    st.markdown(
        f"Cross-validation data: `{report.get('cross_validation_data', 'training_set_only')}`"
    )
    st.markdown(
        f"Holdout metrics data: `{report.get('holdout_metrics_data', 'unknown')}`"
    )

    if len(report["warnings"]) > 0:
        with st.expander("Show modeling warnings", expanded=False):
            for warning in report["warnings"]:
                st.warning(warning)

    (
        overview_tab,
        comparison_tab,
        predictions_tab,
        diagnostic_tab,
        features_tab,
        download_tab,
        location_tab,
    ) = st.tabs(
        [
            "Overview",
            "Model comparison",
            "Predictions",
            "Diagnostics",
            "Selected features",
            "Download files",
            "File locations",
        ]
    )

    with overview_tab:
        st.markdown(
            """
            Modeling is complete. Review model comparison, predictions, diagnostic plots,
            and selected features using the tabs above.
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
                if col in [
                    "accuracy",
                    "balanced_accuracy",
                    "f1_weighted",
                    "cv_accuracy_mean",
                    "cv_balanced_accuracy_mean",
                    "cv_f1_weighted_mean",
                ]
            ]
        else:
            score_cols = [
                col for col in comparison_df.columns
                if col in [
                    "r2",
                    "rmse",
                    "mae",
                    "cv_r2_mean",
                    "cv_rmse_mean",
                    "cv_mae_mean",
                ]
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

    with features_tab:
        selected_features = report.get("feature_columns", [])

        st.markdown(
            f"Selected features used by the best model: `{len(selected_features)}`"
        )

        if len(selected_features) == 0:
            st.info("No selected feature list is available.")
        else:
            selected_features_df = pd.DataFrame(
                {
                    "selected_feature": selected_features,
                }
            )

            st.dataframe(
                selected_features_df.head(100),
                use_container_width=True,
            )

            with st.expander("Show all selected features", expanded=False):
                st.dataframe(
                    selected_features_df,
                    use_container_width=True,
                )

            st.download_button(
                label="Download selected features",
                data=dataframe_to_csv_bytes(selected_features_df),
                file_name="selected_features_best_model.csv",
                mime="text/csv",
                key="download_selected_features_best_model",
            )

        selected_by_model = report.get("selected_feature_columns_by_model", {})

        if isinstance(selected_by_model, dict) and len(selected_by_model) > 0:
            with st.expander("Show selected features by model", expanded=False):
                for model_name, model_features in selected_by_model.items():
                    st.markdown(f"**{model_name}** — {len(model_features)} features")
                    st.dataframe(
                        pd.DataFrame({"selected_feature": model_features}).head(100),
                        use_container_width=True,
                    )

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