from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


SYSTEM_PROMPT = """
You are an expert assistant for agricultural hyperspectral imaging, plant phenotyping,
machine learning evaluation, and spectral feature interpretation.

Produce a careful scientific interpretation based only on the supplied PhenoSpectra results.
Do not invent dataset details that are not provided.

Clearly separate:
1. What the results directly show
2. What is a plausible biological or spectral interpretation
3. What is speculative and needs validation

Avoid overclaiming. Mention limitations such as sample size, class imbalance,
sensor range, preprocessing choices, segmentation quality, and whether evaluation used
holdout testing or training resubstitution.

Write in a clear scientific style that is useful for reviewing the results.
"""


def extract_wavelength_from_feature_name(feature_name: str) -> float | None:
    """
    Extract wavelength from names like:
    mean_wl_860_83 -> 860.83
    std_wl_440_88 -> 440.88
    p90_wl_898_45 -> 898.45
    """
    match = re.search(r"_wl_(\d+)_(\d+)", str(feature_name))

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


def safe_json(obj) -> str:
    try:
        return json.dumps(obj, indent=2, default=str)
    except Exception:
        return str(obj)


def dataframe_preview_text(
    df: pd.DataFrame | None,
    max_rows: int = 10,
    max_columns: int = 12,
) -> str:
    if df is None:
        return "Not available."

    if not isinstance(df, pd.DataFrame):
        return "Not available."

    if df.empty:
        return "Empty table."

    preview_df = df.copy()

    if preview_df.shape[1] > max_columns:
        preview_df = preview_df.iloc[:, :max_columns]

    preview_df = preview_df.head(max_rows)

    return preview_df.to_csv(index=False)


def summarize_predictions(
    predictions_df: pd.DataFrame | None,
    task_type: str,
) -> str:
    if predictions_df is None or predictions_df.empty:
        return "Predictions table not available."

    lines = []

    lines.append(f"Prediction rows available: {predictions_df.shape[0]}")

    if task_type == "classification":
        if "actual_label" in predictions_df.columns and "predicted_label" in predictions_df.columns:
            correct = (
                predictions_df["actual_label"].astype(str)
                == predictions_df["predicted_label"].astype(str)
            )
            lines.append(f"Correct predictions: {int(correct.sum())}")
            lines.append(f"Incorrect predictions: {int((~correct).sum())}")

            if (~correct).sum() > 0:
                mistakes_df = predictions_df.loc[
                    ~correct,
                    ["sample_id", "actual_label", "predicted_label"],
                ].head(10)

                lines.append("Example misclassified samples:")
                lines.append(mistakes_df.to_csv(index=False))

    if task_type == "regression":
        if "actual" in predictions_df.columns and "predicted" in predictions_df.columns:
            actual = pd.to_numeric(predictions_df["actual"], errors="coerce")
            predicted = pd.to_numeric(predictions_df["predicted"], errors="coerce")
            error = predicted - actual
            abs_error = error.abs()

            valid = np.isfinite(error)

            if valid.sum() > 0:
                lines.append(f"Mean error: {float(error[valid].mean()):.4f}")
                lines.append(f"Mean absolute error from predictions table: {float(abs_error[valid].mean()):.4f}")
                lines.append(f"Median absolute error: {float(abs_error[valid].median()):.4f}")
                lines.append(f"Maximum absolute error: {float(abs_error[valid].max()):.4f}")

    lines.append("")
    lines.append("Prediction preview:")
    lines.append(dataframe_preview_text(predictions_df, max_rows=10, max_columns=10))

    return "\n".join(lines)


def summarize_features_for_llm(
    feature_names: list[str],
    max_features: int = 40,
) -> str:
    if not feature_names:
        return "No selected features available."

    rows = []

    for rank, feature in enumerate(feature_names[:max_features], start=1):
        wavelength = extract_wavelength_from_feature_name(feature)
        region = spectral_region_from_wavelength(wavelength)

        rows.append(
            {
                "rank_or_order": rank,
                "feature": feature,
                "wavelength_nm": round(wavelength, 4) if wavelength is not None else None,
                "spectral_region": region,
            }
        )

    feature_df = pd.DataFrame(rows)

    region_counts = (
        feature_df["spectral_region"]
        .value_counts()
        .reset_index()
    )
    region_counts.columns = ["spectral_region", "count"]

    lines = []
    lines.append("Selected/top feature spectral-region summary:")
    lines.append(region_counts.to_csv(index=False))
    lines.append("")
    lines.append("Selected/top feature preview:")
    lines.append(feature_df.to_csv(index=False))

    return "\n".join(lines)


def get_top_ranked_feature_names(
    ranking_df: pd.DataFrame | None,
    max_features: int = 40,
) -> list[str]:
    if ranking_df is None or ranking_df.empty:
        return []

    if "feature" not in ranking_df.columns:
        return []

    return ranking_df["feature"].astype(str).head(max_features).tolist()


def build_llm_interpretation_context(
    crop_or_sample_type: str,
    biological_question: str,
    dataset_notes: str,
    batch_result: dict,
    modeling_result: dict | None = None,
    feature_ranking_df: pd.DataFrame | None = None,
    modeling_feature_source: str | None = None,
) -> str:
    """
    Build a compact but scientifically useful context for the LLM.
    """
    lines = []

    lines.append("# PhenoSpectra AI Interpretation Context")
    lines.append("")
    lines.append("## User-provided context")
    lines.append(f"Crop/sample type: {crop_or_sample_type or 'Not specified'}")
    lines.append(f"Biological question / target meaning: {biological_question or 'Not specified'}")
    lines.append(f"Dataset notes: {dataset_notes or 'Not specified'}")
    lines.append(f"Feature source: {modeling_feature_source or 'Not specified'}")
    lines.append("")

    lines.append("## Batch processing summary")
    lines.append(f"Successful samples: {batch_result.get('successful_count', 'NA')}")
    lines.append(f"Failed samples: {batch_result.get('failed_count', 'NA')}")
    lines.append(f"Output directory exists: {Path(batch_result.get('output_dir', '')).exists() if batch_result.get('output_dir') else 'NA'}")
    lines.append("")

    summary_df = batch_result.get("summary_df")

    if isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
        lines.append("Batch summary table preview:")
        compact_cols = [
            col for col in summary_df.columns
            if "path" not in col.lower()
            and "folder" not in col.lower()
            and "hdr" not in col.lower()
            and "csv" not in col.lower()
        ]

        if compact_cols:
            lines.append(dataframe_preview_text(summary_df[compact_cols], max_rows=10, max_columns=10))
        else:
            lines.append(dataframe_preview_text(summary_df, max_rows=10, max_columns=10))
        lines.append("")

    if modeling_result is None:
        lines.append("## Modeling results")
        lines.append("Modeling results are not available yet.")
        return "\n".join(lines)

    report = modeling_result.get("report", {})
    comparison_df = modeling_result.get("comparison_df")
    predictions_df = modeling_result.get("predictions_df")
    confusion_df = modeling_result.get("confusion_df")

    task_type = report.get("task_type", "unknown")

    lines.append("## Modeling report")
    lines.append(safe_json(report))
    lines.append("")

    lines.append("## Model comparison table")
    lines.append(dataframe_preview_text(comparison_df, max_rows=10, max_columns=14))
    lines.append("")

    if task_type == "classification" and isinstance(confusion_df, pd.DataFrame):
        lines.append("## Confusion matrix")
        lines.append(confusion_df.to_csv())
        lines.append("")

    lines.append("## Predictions summary")
    lines.append(summarize_predictions(predictions_df, task_type=task_type))
    lines.append("")

    selected_features = report.get("feature_columns", [])

    lines.append("## Features used by best model")
    lines.append(summarize_features_for_llm(selected_features, max_features=40))
    lines.append("")

    if isinstance(feature_ranking_df, pd.DataFrame) and not feature_ranking_df.empty:
        lines.append("## Exploratory feature ranking from Feature Selection page")
        lines.append(
            "Important note: this ranking may have been computed on the full dataset and should be treated as exploratory unless stated otherwise."
        )
        lines.append(dataframe_preview_text(feature_ranking_df, max_rows=25, max_columns=10))
        lines.append("")

        top_ranked_features = get_top_ranked_feature_names(feature_ranking_df, max_features=40)

        lines.append("## Top exploratory ranked feature wavelength summary")
        lines.append(summarize_features_for_llm(top_ranked_features, max_features=40))
        lines.append("")

    lines.append("## Required interpretation format")
    lines.append(
        """
Please generate a scientific interpretation report with these sections:

1. Executive summary
2. Dataset and workflow summary
3. Modeling performance interpretation
4. Classification confusion matrix or regression error interpretation
5. Important wavelengths/features and possible biological meaning
6. What is directly supported by the results
7. What is plausible but speculative
8. Limitations and risks
9. Recommended next steps before presenting or publishing

Keep the tone professional and practical.
Do not claim disease physiology or biochemical mechanisms as proven unless the supplied results directly support it.
"""
    )

    return "\n".join(lines)


def call_openai_interpretation(
    context: str,
    model_name: str = "gpt-5",
    api_key: str | None = None,
) -> str:
    """
    Call OpenAI Responses API and return generated interpretation text.
    """
    try:
        from openai import OpenAI
    except Exception as error:
        raise RuntimeError(
            "The openai package is not installed. Run: pip install openai"
        ) from error

    client = OpenAI(api_key=api_key) if api_key else OpenAI()

    response = client.responses.create(
        model=model_name,
        instructions=SYSTEM_PROMPT,
        input=context,
        store=False,
    )

    output_text = getattr(response, "output_text", None)

    if output_text is None or str(output_text).strip() == "":
        raise RuntimeError("OpenAI response did not contain output_text.")

    return str(output_text)


def save_llm_report(
    report_text: str,
    output_dir: str | Path,
    target_column: str | None = None,
) -> Path:
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_target = str(target_column or "target")
    safe_target = (
        safe_target
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )

    report_path = output_dir / f"ai_interpretation_report_{safe_target}.md"
    report_path.write_text(report_text, encoding="utf-8")

    return report_path