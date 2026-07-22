from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from spectraflow.feature_selection import (
    rank_features,
    save_feature_ranking,
)
from ui.helpers import (
    dataframe_to_csv_bytes,
    require_session_keys,
)


st.set_page_config(
    page_title="Feature Selection",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 5. Feature Selection")

st.markdown(
    """
    Feature selection is optional.

    Use it when you want to rank wavelengths, vegetation indices, or engineered features
    before modeling. You can also skip this step and go directly to Modeling Studio.
    """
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
target_columns = st.session_state["modeling_target_columns"]
modeling_output_path = Path(st.session_state["modeling_output_path"])
output_dir = modeling_output_path.parent


# ---------------------------------------------------------------------
# OPTIONAL SKIP
# ---------------------------------------------------------------------

st.header("Optional Step")

skip_col1, skip_col2 = st.columns([2, 1])

with skip_col1:
    st.info(
        "You can skip feature selection and use the full modeling dataset directly in Modeling Studio."
    )

with skip_col2:
    st.page_link(
        "pages/06_Modeling_Studio.py",
        label="Skip: Go to Modeling",
        icon="➡️",
    )

st.divider()


# ---------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------

def extract_wavelength_from_feature_name(feature_name: str) -> float | None:
    """
    Extract wavelength from names like:
    mean_wl_860_83
    std_wl_440_88
    p90_wl_898_45

    Returns 860.83, 440.88, etc.
    """
    match = re.search(r"_wl_(\d+)_(\d+)", feature_name)

    if match is None:
        return None

    whole = match.group(1)
    decimal = match.group(2)

    return float(f"{whole}.{decimal}")


def spectral_region_from_wavelength(wavelength_nm: float | None) -> str:
    if wavelength_nm is None:
        return "non-wavelength feature"

    if wavelength_nm < 500:
        return "blue / visible"
    if wavelength_nm < 570:
        return "green / visible"
    if wavelength_nm < 680:
        return "red / visible"
    if wavelength_nm < 750:
        return "red-edge"
    if wavelength_nm < 1000:
        return "near-infrared / NIR"
    if wavelength_nm < 1400:
        return "shortwave infrared / SWIR-1"
    if wavelength_nm < 1800:
        return "shortwave infrared / SWIR-2"

    return "longer SWIR"


def build_llm_feature_context(
    ranking_df: pd.DataFrame,
    target_column: str,
    crop_or_sample_type: str,
    selected_feature_source: str,
    top_n: int = 20,
) -> str:
    top_df = ranking_df.head(top_n).copy()

    lines = []
    lines.append("I am analyzing hyperspectral imaging data for an agricultural dataset.")
    lines.append(f"Crop/sample type: {crop_or_sample_type}")
    lines.append(f"Feature source: {selected_feature_source}")
    lines.append(f"Prediction target: {target_column}")
    lines.append("")
    lines.append("Top ranked features:")

    for idx, row in top_df.iterrows():
        feature = row["feature"]
        wavelength = extract_wavelength_from_feature_name(str(feature))
        region = spectral_region_from_wavelength(wavelength)

        if wavelength is None:
            wavelength_text = "not directly wavelength-specific"
        else:
            wavelength_text = f"{wavelength:.2f} nm"

        score_parts = []

        for col in top_df.columns:
            if col == "feature":
                continue

            if pd.api.types.is_numeric_dtype(top_df[col]):
                value = row[col]

                if pd.notna(value):
                    score_parts.append(f"{col}={value:.4g}")

        score_text = ", ".join(score_parts[:4])

        lines.append(
            f"{idx + 1}. {feature} | wavelength: {wavelength_text} | "
            f"region: {region} | scores: {score_text}"
        )

    lines.append("")
    lines.append("Please interpret these top hyperspectral features scientifically.")
    lines.append("Focus on possible crop physiology, disease symptoms, pigment changes, water content, tissue structure, and biochemical meaning.")
    lines.append("Also mention which interpretations are strong, which are speculative, and what validation would be needed.")

    return "\n".join(lines)


# ---------------------------------------------------------------------
# 1. DATASET SUMMARY
# ---------------------------------------------------------------------

st.header("1. Modeling Dataset Summary")

summary_col1, summary_col2, summary_col3 = st.columns(3)

summary_col1.metric("Rows", modeling_df.shape[0])
summary_col2.metric("Columns", modeling_df.shape[1])
summary_col3.metric("Target columns", len(target_columns))

st.write(f"Modeling dataset: `{modeling_output_path}`")
st.write(f"Feature source: `{st.session_state.get('modeling_feature_source', 'unknown')}`")

with st.expander("Show modeling dataset preview"):
    st.dataframe(modeling_df.head(), use_container_width=True)

st.divider()


# ---------------------------------------------------------------------
# 2. FEATURE SELECTION SETTINGS
# ---------------------------------------------------------------------

st.header("2. Feature Selection Settings")

settings_col1, settings_col2, settings_col3 = st.columns(3)

with settings_col1:
    target_column = st.selectbox(
        "Target column",
        options=target_columns,
    )

with settings_col2:
    task_type = st.selectbox(
        "Task type",
        options=["auto", "classification", "regression"],
        index=0,
        help="Auto uses target type and number of unique values.",
    )

with settings_col3:
    top_k = st.number_input(
        "Top K features",
        min_value=1,
        max_value=max(1, modeling_df.shape[1] - 1),
        value=min(30, max(1, modeling_df.shape[1] - 1)),
        step=1,
    )

if task_type == "classification":
    method_options = ["anova", "mutual_info"]
    default_methods = ["anova", "mutual_info"]
elif task_type == "regression":
    method_options = ["f_regression", "mutual_info", "correlation"]
    default_methods = ["f_regression", "mutual_info", "correlation"]
else:
    method_options = ["anova", "f_regression", "mutual_info", "correlation"]
    default_methods = ["mutual_info", "correlation"]

methods = st.multiselect(
    "Feature ranking methods",
    options=method_options,
    default=default_methods,
)

random_state = st.number_input(
    "Random state",
    min_value=0,
    max_value=9999,
    value=42,
    step=1,
)

st.info(
    "Feature selection is exploratory. For final scientific modeling, feature selection should be performed inside cross-validation to avoid leakage."
)

run_selection = st.button("Run feature selection", type="primary")


# ---------------------------------------------------------------------
# 3. RUN FEATURE SELECTION
# ---------------------------------------------------------------------

if run_selection:
    if len(methods) == 0:
        st.warning("Select at least one feature selection method.")
    else:
        try:
            with st.spinner("Ranking features..."):
                ranking_df, ranking_report = rank_features(
                    df=modeling_df,
                    target_column=target_column,
                    task_type=task_type,
                    methods=methods,
                    top_k=int(top_k),
                    random_state=int(random_state),
                )

                safe_target = (
                    target_column
                    .replace(" ", "_")
                    .replace("/", "_")
                    .replace("\\", "_")
                )

                ranking_output_path = output_dir / f"feature_ranking_{safe_target}.csv"

                save_feature_ranking(
                    ranking_df=ranking_df,
                    output_path=ranking_output_path,
                )

                st.session_state["feature_ranking_df"] = ranking_df
                st.session_state["feature_ranking_report"] = ranking_report
                st.session_state["feature_ranking_output_path"] = str(ranking_output_path)
                st.session_state["feature_selection_target"] = target_column
                st.session_state["feature_selection_completed"] = True

            st.success("Feature selection completed.")

        except Exception as error:
            st.error("Feature selection failed.")
            st.exception(error)


# ---------------------------------------------------------------------
# 4. RESULTS
# ---------------------------------------------------------------------

if "feature_ranking_df" in st.session_state:
    ranking_df = st.session_state["feature_ranking_df"]
    ranking_report = st.session_state["feature_ranking_report"]
    ranking_output_path = st.session_state["feature_ranking_output_path"]

    st.divider()
    st.header("3. Feature Ranking Results")

    result_col1, result_col2, result_col3 = st.columns(3)

    result_col1.metric("Ranked features shown", ranking_df.shape[0])
    result_col2.metric("Target", ranking_report.get("target_column", "unknown"))
    result_col3.metric("Resolved task", ranking_report.get("task_type", "unknown"))

    st.write(f"Saved feature ranking: `{ranking_output_path}`")

    with st.expander("Show feature selection report"):
        st.json(ranking_report)

    st.subheader("Top Ranked Features")

    st.dataframe(ranking_df, use_container_width=True)

    st.download_button(
        label="Download feature ranking CSV",
        data=dataframe_to_csv_bytes(ranking_df),
        file_name=Path(ranking_output_path).name,
        mime="text/csv",
    )

    numeric_score_columns = [
        col for col in ranking_df.columns
        if col != "feature" and pd.api.types.is_numeric_dtype(ranking_df[col])
    ]

    if len(numeric_score_columns) > 0:
        if "combined_rank_score" in numeric_score_columns:
            default_score_index = numeric_score_columns.index("combined_rank_score")
        else:
            default_score_index = 0

        score_column = st.selectbox(
            "Score column to visualize",
            options=numeric_score_columns,
            index=default_score_index,
        )

        top_plot_df = ranking_df.head(min(30, ranking_df.shape[0])).copy()

        fig_rank = px.bar(
            top_plot_df,
            x=score_column,
            y="feature",
            orientation="h",
            title=f"Top features by {score_column}",
        )

        fig_rank.update_layout(
            yaxis=dict(autorange="reversed"),
            height=700,
        )

        st.plotly_chart(fig_rank, use_container_width=True)

    # -----------------------------------------------------------------
    # 5. LLM-READY INTERPRETATION CONTEXT
    # -----------------------------------------------------------------

    st.divider()
    st.header("4. LLM-Ready Feature Interpretation")

    st.markdown(
        """
        This does not call an LLM yet.  
        It prepares a clean interpretation context that we can later send to an LLM automatically.
        """
    )

    crop_or_sample_type = st.text_input(
        "Crop/sample type for interpretation",
        value=st.session_state.get("crop_or_sample_type", "potato tubers"),
    )

    st.session_state["crop_or_sample_type"] = crop_or_sample_type

    top_n_for_llm = st.slider(
        "Number of top features to include",
        min_value=5,
        max_value=min(50, ranking_df.shape[0]),
        value=min(20, ranking_df.shape[0]),
        step=5,
    )

    llm_context = build_llm_feature_context(
        ranking_df=ranking_df,
        target_column=ranking_report.get("target_column", target_column),
        crop_or_sample_type=crop_or_sample_type,
        selected_feature_source=st.session_state.get("modeling_feature_source", "unknown"),
        top_n=int(top_n_for_llm),
    )

    st.session_state["llm_feature_context"] = llm_context

    st.text_area(
        "LLM interpretation context",
        value=llm_context,
        height=350,
    )

    st.download_button(
        label="Download LLM feature interpretation context",
        data=llm_context.encode("utf-8"),
        file_name="llm_feature_interpretation_context.txt",
        mime="text/plain",
    )

    st.info(
        "Later, this section can call an LLM directly and generate a wavelength interpretation report."
    )

st.divider()

nav_col1, nav_col2, nav_col3 = st.columns(3)

with nav_col1:
    st.page_link(
        "pages/04_Label_Manager.py",
        label="Back: Label Manager",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/06_Modeling_Studio.py",
        label="Skip to Modeling",
        icon="➡️",
    )

with nav_col3:
    st.page_link(
        "pages/06_Modeling_Studio.py",
        label="Next: Modeling Studio",
        icon="✅",
    )