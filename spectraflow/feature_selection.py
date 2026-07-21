from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.preprocessing import LabelEncoder


DEFAULT_NON_FEATURE_COLUMNS = {
    "sample_id",
    "sample_hdr",
    "spectrum_csv",
}


def infer_numeric_feature_columns(
    df: pd.DataFrame,
    target_columns: list[str] | None = None,
    extra_exclude_columns: list[str] | None = None,
) -> list[str]:
    """
    Infer numeric feature columns from a modeling dataset.
    """
    exclude = set(DEFAULT_NON_FEATURE_COLUMNS)

    if target_columns is not None:
        exclude.update(target_columns)

    if extra_exclude_columns is not None:
        exclude.update(extra_exclude_columns)

    feature_columns = []

    for col in df.columns:
        if col in exclude:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            feature_columns.append(col)

    return feature_columns


def infer_task_type(y: pd.Series) -> str:
    """
    Infer whether target is classification or regression.
    """
    y_non_missing = y.dropna()

    if y_non_missing.empty:
        raise ValueError("Target column has no non-missing values.")

    if pd.api.types.is_numeric_dtype(y_non_missing):
        unique_count = y_non_missing.nunique()

        if unique_count <= 10:
            return "classification"

        return "regression"

    return "classification"


def prepare_xy(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare X and y, dropping rows with missing target/features.
    """
    required_cols = feature_columns + [target_column]

    clean_df = df[required_cols].copy()
    clean_df = clean_df.replace([np.inf, -np.inf], np.nan)
    clean_df = clean_df.dropna(axis=0)

    if clean_df.empty:
        raise ValueError("No rows remain after dropping missing values.")

    X = clean_df[feature_columns]
    y = clean_df[target_column]

    return X, y


def rank_features(
    df: pd.DataFrame,
    target_column: str,
    task_type: str = "auto",
    methods: list[str] | None = None,
    feature_columns: list[str] | None = None,
    top_k: int = 30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Rank features using ANOVA/F-regression and Mutual Information.

    Supported methods:
        classification:
            anova
            mutual_info

        regression:
            f_regression
            mutual_info
            correlation
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column not found: {target_column}")

    if task_type == "auto":
        task_type = infer_task_type(df[target_column])

    if task_type not in ["classification", "regression"]:
        raise ValueError("task_type must be auto, classification, or regression.")

    if feature_columns is None:
        feature_columns = infer_numeric_feature_columns(
            df=df,
            target_columns=[target_column],
        )

    if len(feature_columns) == 0:
        raise ValueError("No numeric feature columns found.")

    X, y = prepare_xy(
        df=df,
        target_column=target_column,
        feature_columns=feature_columns,
    )

    if methods is None:
        if task_type == "classification":
            methods = ["anova", "mutual_info"]
        else:
            methods = ["f_regression", "mutual_info", "correlation"]

    result = pd.DataFrame({"feature": feature_columns})

    if task_type == "classification":
        y_encoded = LabelEncoder().fit_transform(y.astype(str))

        if "anova" in methods:
            scores, p_values = f_classif(X, y_encoded)
            result["anova_f_score"] = scores
            result["anova_p_value"] = p_values

        if "mutual_info" in methods:
            mi_scores = mutual_info_classif(
                X,
                y_encoded,
                random_state=random_state,
            )
            result["mutual_info"] = mi_scores

    else:
        y_numeric = pd.to_numeric(y, errors="coerce")

        valid = y_numeric.notna()

        X_reg = X.loc[valid]
        y_reg = y_numeric.loc[valid]

        if X_reg.empty:
            raise ValueError("No valid numeric target rows remain for regression.")

        if "f_regression" in methods:
            scores, p_values = f_regression(X_reg, y_reg)
            result["f_regression_score"] = scores
            result["f_regression_p_value"] = p_values

        if "mutual_info" in methods:
            mi_scores = mutual_info_regression(
                X_reg,
                y_reg,
                random_state=random_state,
            )
            result["mutual_info"] = mi_scores

        if "correlation" in methods:
            correlations = []

            for col in feature_columns:
                corr = np.corrcoef(X_reg[col].values, y_reg.values)[0, 1]
                correlations.append(corr)

            result["pearson_correlation"] = correlations
            result["abs_pearson_correlation"] = np.abs(correlations)

    score_columns = [
        col
        for col in result.columns
        if col not in ["feature"]
        and "p_value" not in col
    ]

    if len(score_columns) == 0:
        raise ValueError("No score columns were calculated.")

    result["combined_rank_score"] = 0.0

    for score_col in score_columns:
        values = result[score_col].replace([np.inf, -np.inf], np.nan).fillna(0)
        max_value = values.max()

        if max_value > 0:
            normalized = values / max_value
        else:
            normalized = values

        result["combined_rank_score"] += normalized

    result = result.sort_values(
        by="combined_rank_score",
        ascending=False,
    ).reset_index(drop=True)

    result["rank"] = np.arange(1, len(result) + 1)

    if top_k is not None:
        result = result.head(int(top_k))

    report = {
        "target_column": target_column,
        "task_type": task_type,
        "n_samples_used": int(len(X)),
        "n_features_available": int(len(feature_columns)),
        "n_features_returned": int(len(result)),
        "methods": methods,
    }

    return result, report


def save_feature_ranking(
    ranking_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """
    Save feature ranking table.
    """
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ranking_df.to_csv(output_path, index=False)
    return output_path