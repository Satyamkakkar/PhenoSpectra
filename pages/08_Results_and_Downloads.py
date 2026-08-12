from __future__ import annotations

from pathlib import Path
import os
import pandas as pd
import plotly.express as px
import streamlit as st

from ui.helpers import (
    dataframe_to_csv_bytes,
    require_session_keys,
)
from ui.spectral_overview import render_dataset_spectral_overview
from ui.theme import apply_theme, page_header

from spectraflow.llm_interpretation import (
    build_llm_interpretation_context,
    call_openai_interpretation,
    save_llm_report,
)

st.set_page_config(
    page_title="Results and Downloads",
    page_icon="",
    layout="wide",
)

apply_theme()

page_header(
    title="Results and Downloads",
    subtitle=(
        "Review final outputs, inspect processed samples, preview generated files, "
        "and download reproducible result tables."
    ),
)

st.markdown(
    "Use this page as the final export center for batch outputs, feature tables, modeling results, and processed sample artifacts."
)

st.divider()


# ---------------------------------------------------------------------
# DATASET SPECTRAL OVERVIEW
# ---------------------------------------------------------------------

with st.expander("Show dataset spectral overview", expanded=False):
    render_dataset_spectral_overview()

st.divider()

require_session_keys(
    required_keys=["batch_result"],
    message="Run Batch Processing first.",
)

batch_result = st.session_state["batch_result"]
output_dir = Path(batch_result["output_dir"]).expanduser().resolve()


# ---------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------

def read_file_bytes(path: str | Path) -> bytes:
    path = Path(path)
    return path.read_bytes()


def file_size_kb(path: str | Path) -> float:
    path = Path(path)
    return path.stat().st_size / 1024


def safe_read_csv(path: str | Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def make_widget_key(prefix: str, value: str | Path) -> str:
    """
    Streamlit needs unique keys when multiple widgets have similar labels/data.
    This helper makes safe widget keys from paths or filenames.
    """
    safe_value = (
        str(value)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(".", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("(", "_")
        .replace(")", "_")
        .replace("[", "_")
        .replace("]", "_")
    )
    return f"{prefix}_{safe_value}"


def compact_preview_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hide long path-like columns from default previews.
    Full tables are still available inside expanders or file-location tabs.
    """
    if df is None or df.empty:
        return df

    hide_cols = []

    for col in df.columns:
        col_lower = str(col).lower()

        if (
            "path" in col_lower
            or "folder" in col_lower
            or "directory" in col_lower
            or "source_file" in col_lower
            or "converted_hdr" in col_lower
            or "sample_hdr" in col_lower
            or "spectrum_csv" in col_lower
            or col_lower.endswith("_hdr")
            or col_lower.endswith("_csv")
        ):
            hide_cols.append(col)

    return df.drop(columns=hide_cols, errors="ignore")


def build_file_table(files: dict[str, Path]) -> pd.DataFrame:
    rows = []

    for filename, path in files.items():
        path = Path(path)

        rows.append(
            {
                "file": filename,
                "exists": path.exists(),
                "size_kb": round(file_size_kb(path), 2) if path.exists() else None,
                "path": str(path),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 1. OUTPUT SUMMARY
# ---------------------------------------------------------------------

st.header("1. Output Folder Summary")

summary_col1, summary_col2, summary_col3 = st.columns(3)

summary_col1.metric("Successful samples", batch_result.get("successful_count", "NA"))
summary_col2.metric("Failed samples", batch_result.get("failed_count", "NA"))
summary_col3.metric("Output exists", "Yes" if output_dir.exists() else "No")

with st.expander("Show output folder location", expanded=False):
    st.code(
        f"Output folder:\n{output_dir}",
        language="text",
    )

if not output_dir.exists():
    st.error("Output folder does not exist.")
    st.stop()

st.divider()


# ---------------------------------------------------------------------
# 2. IMPORTANT DOWNLOADS
# ---------------------------------------------------------------------

st.header("2. Important Downloads")

important_files = {}

if batch_result.get("summary_csv") is not None:
    important_files["batch_summary.csv"] = Path(batch_result["summary_csv"])

if batch_result.get("master_csv") is not None:
    important_files[Path(batch_result["master_csv"]).name] = Path(
        batch_result["master_csv"]
    )

if batch_result.get("engineered_csv") is not None:
    important_files["engineered_features.csv"] = Path(batch_result["engineered_csv"])

if batch_result.get("failed_csv") is not None:
    important_files["failed_samples.csv"] = Path(batch_result["failed_csv"])

if "modeling_output_path" in st.session_state:
    important_files[Path(st.session_state["modeling_output_path"]).name] = Path(
        st.session_state["modeling_output_path"]
    )

if "feature_ranking_output_path" in st.session_state:
    important_files[Path(st.session_state["feature_ranking_output_path"]).name] = Path(
        st.session_state["feature_ranking_output_path"]
    )

if "modeling_saved_paths" in st.session_state:
    modeling_saved_paths = st.session_state["modeling_saved_paths"]

    for key, path in modeling_saved_paths.items():
        if path is not None:
            important_files[Path(path).name] = Path(path)

if "feature_export_paths" in st.session_state:
    for filename, path in st.session_state["feature_export_paths"].items():
        important_files[filename] = Path(path)

if len(important_files) == 0:
    st.info("No important files found yet.")
else:
    important_df = build_file_table(important_files)
    existing_files = {
        filename: Path(path)
        for filename, path in important_files.items()
        if Path(path).exists()
    }

    important_overview_tab, important_download_tab, important_preview_tab, important_location_tab = st.tabs(
        [
            "Overview",
            "Download selected file",
            "Preview selected table",
            "File locations",
        ]
    )

    with important_overview_tab:
        overview_col1, overview_col2, overview_col3 = st.columns(3)

        overview_col1.metric("Important files", len(important_df))
        overview_col2.metric("Available files", int(important_df["exists"].sum()))
        overview_col3.metric(
            "CSV files",
            int(important_df["file"].astype(str).str.endswith(".csv").sum()),
        )

        st.markdown("Important generated files are summarized below without showing full directories.")

        st.dataframe(
            important_df.drop(columns=["path"], errors="ignore"),
            use_container_width=True,
        )

    with important_download_tab:
        if len(existing_files) == 0:
            st.info("No downloadable important files found.")
        else:
            selected_important_file = st.selectbox(
                "Choose important file",
                options=list(existing_files.keys()),
                key="select_important_file_download_tab",
            )

            selected_path = existing_files[selected_important_file]

            st.download_button(
                label=f"Download {selected_important_file}",
                data=read_file_bytes(selected_path),
                file_name=selected_important_file,
                mime=(
                    "text/csv"
                    if selected_important_file.endswith(".csv")
                    else "application/octet-stream"
                ),
                key=make_widget_key("download_important", selected_important_file),
            )

    with important_preview_tab:
        csv_files = {
            filename: path
            for filename, path in existing_files.items()
            if filename.endswith(".csv")
        }

        if len(csv_files) == 0:
            st.info("No CSV files available for preview.")
        else:
            selected_preview_file = st.selectbox(
                "Choose CSV table to preview",
                options=list(csv_files.keys()),
                key="select_important_file_preview_tab",
            )

            selected_preview_path = csv_files[selected_preview_file]
            preview_df = safe_read_csv(selected_preview_path)

            if preview_df is None:
                st.warning("Could not preview this CSV file.")
            else:
                st.markdown(
                    f"`{selected_preview_file}`: {preview_df.shape[0]} rows × {preview_df.shape[1]} columns"
                )

                st.dataframe(
                    compact_preview_table(preview_df).head(30),
                    use_container_width=True,
                )

                with st.expander("Show full table with path columns", expanded=False):
                    st.dataframe(
                        preview_df.head(50),
                        use_container_width=True,
                    )

    with important_location_tab:
        st.markdown("Internal file locations are shown here only when needed.")

        st.dataframe(
            important_df,
            use_container_width=True,
        )

        if len(existing_files) > 0:
            selected_location_file = st.selectbox(
                "Choose file location to view",
                options=list(existing_files.keys()),
                key="select_important_file_location_tab",
            )

            st.code(
                f"{selected_location_file}:\n{existing_files[selected_location_file]}",
                language="text",
            )

st.divider()


# ---------------------------------------------------------------------
# 3. SEPARATE FEATURE TABLES
# ---------------------------------------------------------------------

st.header("3. Separate Feature Tables")

feature_table_sources: dict[str, pd.DataFrame | Path] = {}

if "feature_export_tables" in st.session_state:
    for filename, table in st.session_state["feature_export_tables"].items():
        feature_table_sources[filename] = table

else:
    feature_tables_dir = output_dir / "feature_tables"

    if feature_tables_dir.exists():
        feature_csvs = sorted(feature_tables_dir.glob("*.csv"))

        for path in feature_csvs:
            feature_table_sources[path.name] = path

if len(feature_table_sources) == 0:
    st.info("No separate feature tables found yet.")
else:

    def load_feature_table(filename: str) -> pd.DataFrame:
        source = feature_table_sources[filename]

        if isinstance(source, pd.DataFrame):
            return source

        return pd.read_csv(source)

    feature_overview_tab, feature_inspect_tab, feature_download_tab = st.tabs(
        [
            "Overview",
            "Inspect feature table",
            "Download feature tables",
        ]
    )

    with feature_overview_tab:
        st.markdown(
            "Separate feature tables allow you to export specific feature groups such as mean spectra, standard deviation spectra, indices, or combined selected features."
        )

        feature_table_summary_rows = []

        for filename, source in feature_table_sources.items():
            if isinstance(source, pd.DataFrame):
                rows, cols = source.shape
                size_kb = None
            else:
                rows = None
                cols = None
                size_kb = round(file_size_kb(source), 2) if Path(source).exists() else None

            feature_table_summary_rows.append(
                {
                    "file": filename,
                    "rows": rows,
                    "columns": cols,
                    "size_kb": size_kb,
                }
            )

        st.dataframe(
            pd.DataFrame(feature_table_summary_rows),
            use_container_width=True,
        )

    with feature_inspect_tab:
        feature_file = st.selectbox(
            "Choose feature table to inspect",
            options=list(feature_table_sources.keys()),
            key="select_feature_export_table",
        )

        feature_df = load_feature_table(feature_file)

        st.markdown(
            f"`{feature_file}`: {feature_df.shape[0]} rows × {feature_df.shape[1]} columns"
        )

        st.dataframe(
            compact_preview_table(feature_df).head(30),
            use_container_width=True,
        )

        with st.expander("Show full feature table", expanded=False):
            st.dataframe(
                feature_df.head(50),
                use_container_width=True,
            )

    with feature_download_tab:
        selected_download_feature_file = st.selectbox(
            "Choose feature table to download",
            options=list(feature_table_sources.keys()),
            key="select_feature_export_table_download",
        )

        selected_feature_df = load_feature_table(selected_download_feature_file)

        st.download_button(
            label=f"Download {selected_download_feature_file}",
            data=dataframe_to_csv_bytes(selected_feature_df),
            file_name=selected_download_feature_file,
            mime="text/csv",
            key=make_widget_key(
                "download_feature_table_selected",
                selected_download_feature_file,
            ),
        )

        with st.expander("Download all separate feature tables", expanded=False):
            for filename in feature_table_sources:
                table = load_feature_table(filename)

                st.download_button(
                    label=f"Download {filename}",
                    data=dataframe_to_csv_bytes(table),
                    file_name=filename,
                    mime="text/csv",
                    key=make_widget_key("download_all_feature_tables", filename),
                )

st.divider()


# ---------------------------------------------------------------------
# 4. INSPECT PROCESSED SAMPLE
# ---------------------------------------------------------------------

st.header("4. Inspect Processed Sample")

summary_df = batch_result.get("summary_df")

if summary_df is None:
    summary_path = batch_result.get("summary_csv")

    if summary_path is not None and Path(summary_path).exists():
        summary_df = pd.read_csv(summary_path)

if summary_df is None or summary_df.empty:
    st.info("No batch summary available.")
else:
    sample_options = summary_df["sample_id"].astype(str).tolist()

    selected_sample_id = st.selectbox(
        "Choose processed sample",
        options=sample_options,
        key="select_processed_sample",
    )

    selected_row = summary_df[
        summary_df["sample_id"].astype(str) == selected_sample_id
    ].iloc[0]

    st.markdown(f"Selected sample: `{selected_sample_id}`")

    with st.expander("Show sample processing summary", expanded=False):
        st.dataframe(
            selected_row.to_frame("value"),
            use_container_width=True,
        )

    spectrum_csv = selected_row.get("spectrum_csv", None)

    if spectrum_csv is not None and pd.notna(spectrum_csv):
        sample_output_dir = Path(spectrum_csv).expanduser().resolve().parent
    else:
        sample_output_dir = output_dir / selected_sample_id

    with st.expander("Show sample output folder location", expanded=False):
        st.code(
            f"Sample output folder:\n{sample_output_dir}",
            language="text",
        )

    image_paths = {
        "Segmentation band": sample_output_dir / "segmentation_band.png",
        "Mask": sample_output_dir / "mask.png",
        "Overlay": sample_output_dir / "overlay.png",
    }

    image_col1, image_col2, image_col3 = st.columns(3)

    for col, (label, image_path) in zip(
        [image_col1, image_col2, image_col3],
        image_paths.items(),
    ):
        with col:
            if image_path.exists():
                st.image(
                    str(image_path),
                    caption=label,
                    use_container_width=True,
                )

                st.download_button(
                    label=f"Download {label}",
                    data=read_file_bytes(image_path),
                    file_name=image_path.name,
                    mime="application/octet-stream",
                    key=make_widget_key(
                        f"download_sample_image_{label}",
                        f"{selected_sample_id}_{image_path.name}",
                    ),
                )
            else:
                st.warning(f"{label} image not found.")

    if spectrum_csv is not None and pd.notna(spectrum_csv):
        spectrum_path = Path(spectrum_csv)

        if spectrum_path.exists():
            spectrum_df = pd.read_csv(spectrum_path)

            st.subheader("Mean Spectrum")

            if "wavelength_nm" in spectrum_df.columns:
                x_col = "wavelength_nm"
                x_label = "Wavelength (nm)"
            else:
                x_col = "band_index"
                x_label = "Band index"

            y_col = (
                "mean_intensity"
                if "mean_intensity" in spectrum_df.columns
                else spectrum_df.columns[-1]
            )

            fig_spectrum = px.line(
                spectrum_df,
                x=x_col,
                y=y_col,
                title=f"Mean spectrum — {selected_sample_id}",
                labels={
                    x_col: x_label,
                    y_col: "Mean intensity / reflectance",
                },
            )

            fig_spectrum.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig_spectrum, use_container_width=True)

            st.download_button(
                label="Download this sample mean spectrum CSV",
                data=read_file_bytes(spectrum_path),
                file_name=f"{selected_sample_id}_mean_spectrum.csv",
                mime="text/csv",
                key=make_widget_key(
                    "download_sample_mean_spectrum",
                    f"{selected_sample_id}_{spectrum_path.name}",
                ),
            )

            with st.expander("Show spectrum table", expanded=False):
                st.dataframe(
                    spectrum_df,
                    use_container_width=True,
                )
        else:
            st.warning("Spectrum CSV not found for this sample.")

st.divider()


# ---------------------------------------------------------------------
# 5. ALL GENERATED FILES
# ---------------------------------------------------------------------

st.header("5. All Generated Files")

all_files = sorted(
    [
        path
        for path in output_dir.rglob("*")
        if path.is_file()
    ]
)

if len(all_files) == 0:
    st.info("No files found in output folder.")
else:
    file_rows = []

    for path in all_files:
        file_rows.append(
            {
                "file": path.name,
                "extension": path.suffix,
                "size_kb": round(file_size_kb(path), 2),
                "relative_path": str(path.relative_to(output_dir)),
                "full_path": str(path),
            }
        )

    all_files_df = pd.DataFrame(file_rows)

    generated_overview_tab, generated_preview_tab, generated_location_tab = st.tabs(
        [
            "Overview",
            "Preview or download file",
            "File locations",
        ]
    )

    with generated_overview_tab:
        generated_col1, generated_col2, generated_col3 = st.columns(3)

        generated_col1.metric("Generated files", len(all_files_df))
        generated_col2.metric(
            "CSV files",
            int((all_files_df["extension"] == ".csv").sum()),
        )
        generated_col3.metric(
            "Image files",
            int(all_files_df["extension"].str.lower().isin([".png", ".jpg", ".jpeg"]).sum()),
        )

        st.dataframe(
            all_files_df.drop(columns=["full_path"], errors="ignore"),
            use_container_width=True,
        )

    with generated_preview_tab:
        selected_generated_file = st.selectbox(
            "Preview/download generated file",
            options=all_files_df["relative_path"].tolist(),
            key="select_generated_file",
        )

        selected_generated_path = output_dir / selected_generated_file

        if selected_generated_path.suffix.lower() == ".csv":
            selected_generated_df = pd.read_csv(selected_generated_path)

            st.markdown(
                f"`{selected_generated_file}`: "
                f"{selected_generated_df.shape[0]} rows × {selected_generated_df.shape[1]} columns"
            )

            st.dataframe(
                compact_preview_table(selected_generated_df).head(30),
                use_container_width=True,
            )

            with st.expander("Show full table with path columns", expanded=False):
                st.dataframe(
                    selected_generated_df.head(50),
                    use_container_width=True,
                )

            st.download_button(
                label=f"Download {selected_generated_path.name}",
                data=read_file_bytes(selected_generated_path),
                file_name=selected_generated_path.name,
                mime="text/csv",
                key=make_widget_key("download_generated_csv", selected_generated_file),
            )

        elif selected_generated_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            st.image(
                str(selected_generated_path),
                caption=selected_generated_file,
                use_container_width=True,
            )

            st.download_button(
                label=f"Download {selected_generated_path.name}",
                data=read_file_bytes(selected_generated_path),
                file_name=selected_generated_path.name,
                mime="application/octet-stream",
                key=make_widget_key("download_generated_image", selected_generated_file),
            )

        else:
            st.download_button(
                label=f"Download {selected_generated_path.name}",
                data=read_file_bytes(selected_generated_path),
                file_name=selected_generated_path.name,
                mime="application/octet-stream",
                key=make_widget_key("download_generated_other", selected_generated_file),
            )

    with generated_location_tab:
        st.markdown("Full generated file paths are shown here only when needed.")

        st.dataframe(
            all_files_df,
            use_container_width=True,
        )

        selected_generated_location = st.selectbox(
            "Choose generated file location",
            options=all_files_df["relative_path"].tolist(),
            key="select_generated_location_file",
        )

        selected_location_path = output_dir / selected_generated_location

        st.code(
            f"{selected_generated_location}:\n{selected_location_path}",
            language="text",
        )

st.divider()

# ---------------------------------------------------------------------
# 6. AI INTERPRETATION REPORT
# ---------------------------------------------------------------------

st.header("6. AI Interpretation Report")

st.markdown(
    """
    Generate a scientific interpretation based on the actual PhenoSpectra results:
    batch processing summary, selected features, model metrics, predictions,
    and confusion matrix or regression errors.
    """
)

modeling_result_for_llm = st.session_state.get("modeling_result")
feature_ranking_for_llm = st.session_state.get("feature_ranking_df")
modeling_feature_source_for_llm = st.session_state.get(
    "modeling_feature_source",
    "unknown",
)

if modeling_result_for_llm is None:
    st.info("Run Modeling Studio first to generate an AI interpretation report.")
else:
    report_for_llm = modeling_result_for_llm.get("report", {})
    target_for_llm = report_for_llm.get("target_column", "target")

    llm_col1, llm_col2 = st.columns(2)

    with llm_col1:
        crop_or_sample_type = st.text_input(
            "Crop/sample type",
            value=st.session_state.get(
                "llm_crop_or_sample_type",
                "soybean samples",
            ),
            help="Example: soybean leaves, potato tubers, sunflower seeds, weed seedlings.",
        )

    with llm_col2:
        biological_question = st.text_input(
            "Biological question / target meaning",
            value=st.session_state.get(
                "llm_biological_question",
                f"Interpret prediction target: {target_for_llm}",
            ),
            help="Example: treatment classification, disease severity prediction, genotype classification.",
        )

    dataset_notes = st.text_area(
        "Dataset notes for the AI report",
        value=st.session_state.get(
            "llm_dataset_notes",
            "Use only the available app outputs. Mark biological interpretations as plausible, not proven, unless directly supported.",
        ),
        height=110,
    )

    st.session_state["llm_crop_or_sample_type"] = crop_or_sample_type
    st.session_state["llm_biological_question"] = biological_question
    st.session_state["llm_dataset_notes"] = dataset_notes

    context_text = build_llm_interpretation_context(
        crop_or_sample_type=crop_or_sample_type,
        biological_question=biological_question,
        dataset_notes=dataset_notes,
        batch_result=batch_result,
        modeling_result=modeling_result_for_llm,
        feature_ranking_df=feature_ranking_for_llm,
        modeling_feature_source=modeling_feature_source_for_llm,
    )

    manual_chatgpt_prompt = f"""
You are helping interpret results from PhenoSpectra, a hyperspectral imaging workflow platform.

Please generate a scientific interpretation report based only on the context below.

Important rules:
- Do not invent dataset details that are not provided.
- Do not overclaim biological mechanisms.
- Separate direct results from plausible interpretation.
- Mention limitations such as sample size, class imbalance, segmentation quality, preprocessing, sensor range, and evaluation mode.
- Keep the language clear and professional.
- Focus on what the model results and selected wavelengths/features suggest.

Use this structure:

1. Executive summary
2. Dataset and workflow summary
3. Modeling performance interpretation
4. Confusion matrix or prediction-error interpretation
5. Important wavelengths/features and possible biological meaning
6. What is directly supported by the results
7. What is plausible but speculative
8. Limitations and risks
9. Recommended next steps

Here is the PhenoSpectra context:

{context_text}
""".strip()

    st.session_state["llm_interpretation_context"] = context_text
    st.session_state["manual_chatgpt_prompt"] = manual_chatgpt_prompt

    (
        manual_tab,
        context_tab,
        api_tab,
        saved_tab,
    ) = st.tabs(
        [
            "Manual ChatGPT mode",
            "Context preview",
            "API mode optional",
            "Saved report",
        ]
    )

    with manual_tab:
        st.success(
            "Manual ChatGPT mode is ready. This does not require OpenAI API credits."
        )

        st.markdown(
            """
            Copy the prompt below and paste it into ChatGPT.  
            After ChatGPT generates the interpretation, you can paste the final report back into the box below and save it.
            """
        )

        st.text_area(
            "Copy this prompt into ChatGPT",
            value=manual_chatgpt_prompt,
            height=450,
            key="manual_chatgpt_prompt_text_area",
        )

        st.download_button(
            label="Download manual ChatGPT prompt",
            data=manual_chatgpt_prompt.encode("utf-8"),
            file_name=f"manual_chatgpt_prompt_{target_for_llm}.txt",
            mime="text/plain",
            key="download_manual_chatgpt_prompt",
        )

        st.divider()

        pasted_report = st.text_area(
            "Paste generated interpretation report here",
            value=st.session_state.get("manual_llm_report_text", ""),
            height=350,
            key="manual_llm_report_input",
            help="After generating the report in ChatGPT, paste it here to save it with the project outputs.",
        )

        if pasted_report.strip():
            st.session_state["manual_llm_report_text"] = pasted_report

        save_manual_report = st.button(
            "Save pasted AI interpretation report",
            type="primary",
            key="save_manual_ai_interpretation_report",
        )

        if save_manual_report:
            if not pasted_report.strip():
                st.warning("Paste the generated interpretation report first.")
            else:
                try:
                    manual_report_path = save_llm_report(
                        report_text=pasted_report,
                        output_dir=output_dir,
                        target_column=target_for_llm,
                    )

                    st.session_state["llm_report_text"] = pasted_report
                    st.session_state["llm_report_path"] = str(manual_report_path)

                    st.success("AI interpretation report saved successfully.")

                except Exception as error:
                    st.error("Could not save AI interpretation report.")
                    st.exception(error)

    with context_tab:
        st.markdown(
            "This is the summarized PhenoSpectra context. Raw hyperspectral cubes are not included."
        )

        with st.expander("Show full AI context", expanded=False):
            st.text_area(
                "AI context",
                value=context_text,
                height=450,
                key="llm_context_preview_text_area",
            )

        st.download_button(
            label="Download AI context",
            data=context_text.encode("utf-8"),
            file_name=f"ai_context_{target_for_llm}.txt",
            mime="text/plain",
            key="download_llm_context",
        )

    with api_tab:
        st.markdown(
            """
            API mode is optional. Use this only if you have OpenAI API credits available.
            Manual ChatGPT mode works without API credits.
            """
        )

        llm_settings_col1, llm_settings_col2 = st.columns(2)

        with llm_settings_col1:
            llm_model_name = st.text_input(
                "LLM model",
                value=st.session_state.get("llm_model_name", "gpt-5"),
                help="Default uses the OpenAI Responses API model name.",
            )

        with llm_settings_col2:
            env_key_available = bool(os.getenv("OPENAI_API_KEY"))

            if env_key_available:
                st.success("OPENAI_API_KEY found in environment.")
            else:
                st.warning("OPENAI_API_KEY not found in environment.")

        optional_api_key = st.text_input(
            "Optional API key for this session",
            value="",
            type="password",
            help="Leave blank if OPENAI_API_KEY is already set in your terminal.",
        )

        generate_llm_report = st.button(
            "Generate AI interpretation report using API",
            type="primary",
            key="generate_ai_interpretation_report_api",
        )

        if generate_llm_report:
            if not env_key_available and optional_api_key.strip() == "":
                st.error(
                    "No API key found. Use Manual ChatGPT mode or set OPENAI_API_KEY."
                )
            else:
                try:
                    with st.spinner("Generating AI interpretation report..."):
                        llm_report_text = call_openai_interpretation(
                            context=context_text,
                            model_name=llm_model_name.strip() or "gpt-5",
                            api_key=optional_api_key.strip() or None,
                        )

                        llm_report_path = save_llm_report(
                            report_text=llm_report_text,
                            output_dir=output_dir,
                            target_column=target_for_llm,
                        )

                        st.session_state["llm_report_text"] = llm_report_text
                        st.session_state["llm_report_path"] = str(llm_report_path)

                    st.success("AI interpretation report generated successfully.")

                except Exception as error:
                    st.error("AI interpretation generation failed.")
                    st.exception(error)

        if "llm_report_text" in st.session_state:
            st.subheader("AI Interpretation Report")

            st.markdown(st.session_state["llm_report_text"])

            st.download_button(
                label="Download AI interpretation report",
                data=st.session_state["llm_report_text"].encode("utf-8"),
                file_name=Path(
                    st.session_state.get(
                        "llm_report_path",
                        "ai_interpretation_report.md",
                    )
                ).name,
                mime="text/markdown",
                key="download_ai_interpretation_report_from_api_tab",
            )

    with saved_tab:
        if "llm_report_text" not in st.session_state:
            st.info("No AI interpretation report has been saved yet.")
        else:
            st.markdown(st.session_state["llm_report_text"])

            with st.expander("Show saved report path", expanded=False):
                st.code(
                    st.session_state.get(
                        "llm_report_path",
                        "Report path not available.",
                    ),
                    language="text",
                )

            st.download_button(
                label="Download saved AI report",
                data=st.session_state["llm_report_text"].encode("utf-8"),
                file_name=Path(
                    st.session_state.get(
                        "llm_report_path",
                        "ai_interpretation_report.md",
                    )
                ).name,
                mime="text/markdown",
                key="download_ai_interpretation_report_from_saved_tab",
            )

st.divider()

# ---------------------------------------------------------------------
# NAVIGATION
# ---------------------------------------------------------------------

nav_col1, nav_col2 = st.columns(2)

with nav_col1:
    st.page_link(
        "pages/07_Modeling_Studio.py",
        label="Back: Modeling Studio",
        icon="⬅️",
    )

with nav_col2:
    st.page_link(
        "pages/01_Dataset_Loader.py",
        label="Start New Workflow",
        icon="🔁",
    )