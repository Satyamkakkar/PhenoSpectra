from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR


DEFAULT_NON_FEATURE_COLUMNS = {
    "sample_id",
    "sample_hdr",
    "spectrum_csv",
}


def infer_modeling_task_type(y: pd.Series) -> str:
    """
    Infer classification vs regression from target column.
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


def infer_numeric_feature_columns(
    df: pd.DataFrame,
    target_columns_to_exclude: list[str] | None = None,
    extra_exclude_columns: list[str] | None = None,
) -> list[str]:
    """
    Infer numeric columns to use as features.
    """
    exclude = set(DEFAULT_NON_FEATURE_COLUMNS)

    if target_columns_to_exclude is not None:
        exclude.update(target_columns_to_exclude)

    if extra_exclude_columns is not None:
        exclude.update(extra_exclude_columns)

    feature_columns = []

    for col in df.columns:
        if col in exclude:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            feature_columns.append(col)

    return feature_columns


def prepare_modeling_xy(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    feature_columns: list[str] | None = None,
    target_columns_to_exclude: list[str] | None = None,
    top_feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str], LabelEncoder | None, pd.DataFrame]:
    """
    Prepare X and y for modeling.

    - Drops rows with missing target.
    - Drops all-NaN feature columns.
    - Imputes remaining missing feature values using median.
    - Encodes classification target if needed.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column not found: {target_column}")

    data = df.copy()

    if feature_columns is None:
        feature_columns = infer_numeric_feature_columns(
            df=data,
            target_columns_to_exclude=target_columns_to_exclude or [target_column],
        )

    if top_feature_columns is not None and len(top_feature_columns) > 0:
        feature_columns = [col for col in top_feature_columns if col in feature_columns]

    if len(feature_columns) == 0:
        raise ValueError("No numeric feature columns found for modeling.")

    model_df = data[["sample_id", target_column] + feature_columns].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)
    model_df = model_df.dropna(subset=[target_column])

    if model_df.empty:
        raise ValueError("No rows remain after dropping missing target values.")

    X = model_df[feature_columns].copy()

    all_nan_cols = X.columns[X.isna().all()].tolist()

    if len(all_nan_cols) > 0:
        X = X.drop(columns=all_nan_cols)
        feature_columns = [col for col in feature_columns if col not in all_nan_cols]

    if len(feature_columns) == 0:
        raise ValueError("All feature columns were NaN.")

    median_values = X.median(numeric_only=True)
    X = X.fillna(median_values).fillna(0)

    y_raw = model_df[target_column]

    label_encoder = None

    if task_type == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
    else:
        y = pd.to_numeric(y_raw, errors="coerce").values
        valid = np.isfinite(y)

        X = X.loc[valid]
        y = y[valid]
        model_df = model_df.loc[valid]

        if len(y) == 0:
            raise ValueError("No valid numeric target values remain.")

    return X, y, feature_columns, label_encoder, model_df


def build_model_specs(
    task_type: str,
    n_train_samples: int,
    n_features: int,
    random_state: int = 42,
    pls_components: int = 5,
) -> dict:
    """
    Build baseline model dictionary.
    """
    if task_type == "classification":
        k_neighbors = max(1, min(5, n_train_samples))

        return {
            "Logistic Regression": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=2000,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "SVM RBF": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            probability=True,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                random_state=random_state,
                class_weight="balanced",
            ),
            "kNN": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        KNeighborsClassifier(
                            n_neighbors=k_neighbors,
                        ),
                    ),
                ]
            ),
        }

    if task_type == "regression":
        safe_pls_components = max(
            1,
            min(int(pls_components), n_features, max(1, n_train_samples - 1)),
        )

        return {
            "Ridge Regression": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=1.0)),
                ]
            ),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=300,
                random_state=random_state,
            ),
            "SVR RBF": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1)),
                ]
            ),
            "PLS Regression": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        PLSRegression(
                            n_components=safe_pls_components,
                        ),
                    ),
                ]
            ),
        }

    raise ValueError("task_type must be classification or regression.")


def _can_use_holdout_split(
    y: np.ndarray,
    task_type: str,
    test_size: float,
) -> tuple[bool, str | None]:
    n_samples = len(y)

    if n_samples < 6:
        return False, "Dataset is very small, so holdout testing was skipped."

    if task_type == "classification":
        classes, counts = np.unique(y, return_counts=True)

        if len(classes) < 2:
            raise ValueError("Classification requires at least two classes.")

        if counts.min() < 2:
            return False, "At least one class has fewer than 2 samples, so stratified holdout was skipped."

        n_test = int(np.ceil(n_samples * test_size))

        if n_test < len(classes):
            return False, "Test set would be smaller than number of classes, so holdout was skipped."

    return True, None


def _get_cv(
    y: np.ndarray,
    task_type: str,
    requested_folds: int,
    random_state: int,
):
    if requested_folds < 2:
        return None, "Cross-validation disabled."

    n_samples = len(y)

    if task_type == "classification":
        _, counts = np.unique(y, return_counts=True)
        max_folds = int(counts.min())

        if max_folds < 2:
            return None, "Cross-validation skipped because at least one class has fewer than 2 samples."

        n_splits = min(requested_folds, max_folds)

        return (
            StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            ),
            None,
        )

    n_splits = min(requested_folds, n_samples)

    if n_splits < 2:
        return None, "Cross-validation skipped because there are too few samples."

    return (
        KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state,
        ),
        None,
    )


def _flatten_predictions(predictions) -> np.ndarray:
    return np.asarray(predictions).reshape(-1)


def evaluate_classification(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }


def evaluate_regression(y_true, y_pred) -> dict:
    y_pred = _flatten_predictions(y_pred)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def run_modeling_experiment(
    df: pd.DataFrame,
    target_column: str,
    task_type: str = "auto",
    model_names: list[str] | None = None,
    test_size: float = 0.25,
    cv_folds: int = 5,
    random_state: int = 42,
    feature_columns: list[str] | None = None,
    target_columns_to_exclude: list[str] | None = None,
    top_feature_columns: list[str] | None = None,
    pls_components: int = 5,
) -> dict:
    """
    Run baseline modeling experiment.
    """
    warnings = []

    if task_type == "auto":
        task_type = infer_modeling_task_type(df[target_column])

    if task_type not in ["classification", "regression"]:
        raise ValueError("task_type must be auto, classification, or regression.")

    X, y, used_feature_columns, label_encoder, model_df = prepare_modeling_xy(
        df=df,
        target_column=target_column,
        task_type=task_type,
        feature_columns=feature_columns,
        target_columns_to_exclude=target_columns_to_exclude,
        top_feature_columns=top_feature_columns,
    )

    can_holdout, holdout_warning = _can_use_holdout_split(
        y=y,
        task_type=task_type,
        test_size=test_size,
    )

    if holdout_warning:
        warnings.append(holdout_warning)

    if can_holdout:
        stratify = y if task_type == "classification" else None

        X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
            X,
            y,
            model_df.index.values,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
        evaluation_mode = "holdout_test"
    else:
        X_train = X
        X_test = X
        y_train = y
        y_test = y
        test_idx = model_df.index.values
        evaluation_mode = "training_resubstitution"
        warnings.append(
            "Metrics are calculated on training data only. This is useful for software testing, not scientific model evaluation."
        )

    model_specs = build_model_specs(
        task_type=task_type,
        n_train_samples=len(X_train),
        n_features=len(used_feature_columns),
        random_state=random_state,
        pls_components=pls_components,
    )

    if model_names is None or len(model_names) == 0:
        selected_model_specs = model_specs
    else:
        selected_model_specs = {
            name: model_specs[name]
            for name in model_names
            if name in model_specs
        }

    if len(selected_model_specs) == 0:
        raise ValueError("No valid models selected.")

    cv, cv_warning = _get_cv(
        y=y,
        task_type=task_type,
        requested_folds=cv_folds,
        random_state=random_state,
    )

    if cv_warning:
        warnings.append(cv_warning)

    comparison_rows = []
    prediction_tables = {}
    fitted_models = {}

    best_model_name = None
    best_score = -np.inf

    for model_name, estimator in selected_model_specs.items():
        model = clone(estimator)

        model.fit(X_train, y_train)
        y_pred = _flatten_predictions(model.predict(X_test))

        if task_type == "classification":
            metrics = evaluate_classification(y_test, y_pred)
            primary_score = metrics["f1_weighted"]
        else:
            metrics = evaluate_regression(y_test, y_pred)
            primary_score = metrics["r2"]

        row = {
            "model": model_name,
            "task_type": task_type,
            "evaluation_mode": evaluation_mode,
            "n_samples": int(len(X)),
            "n_features": int(len(used_feature_columns)),
        }
        row.update(metrics)

        if cv is not None:
            try:
                if task_type == "classification":
                    scoring = {
                        "cv_accuracy": "accuracy",
                        "cv_balanced_accuracy": "balanced_accuracy",
                        "cv_f1_weighted": "f1_weighted",
                    }
                else:
                    scoring = {
                        "cv_r2": "r2",
                        "cv_neg_mse": "neg_mean_squared_error",
                        "cv_neg_mae": "neg_mean_absolute_error",
                    }

                cv_result = cross_validate(
                    clone(estimator),
                    X,
                    y,
                    cv=cv,
                    scoring=scoring,
                    n_jobs=None,
                    error_score=np.nan,
                )

                if task_type == "classification":
                    row["cv_accuracy_mean"] = float(np.nanmean(cv_result["test_cv_accuracy"]))
                    row["cv_balanced_accuracy_mean"] = float(np.nanmean(cv_result["test_cv_balanced_accuracy"]))
                    row["cv_f1_weighted_mean"] = float(np.nanmean(cv_result["test_cv_f1_weighted"]))
                else:
                    row["cv_r2_mean"] = float(np.nanmean(cv_result["test_cv_r2"]))
                    row["cv_rmse_mean"] = float(
                        np.sqrt(-np.nanmean(cv_result["test_cv_neg_mse"]))
                    )
                    row["cv_mae_mean"] = float(-np.nanmean(cv_result["test_cv_neg_mae"]))

            except Exception as error:
                row["cv_error"] = str(error)

        comparison_rows.append(row)

        pred_df = pd.DataFrame(
            {
                "sample_id": model_df.loc[test_idx, "sample_id"].values
                if "sample_id" in model_df.columns
                else test_idx,
                "actual": y_test,
                "predicted": y_pred,
                "model": model_name,
            }
        )

        if task_type == "classification" and label_encoder is not None:
            pred_df["actual_label"] = label_encoder.inverse_transform(
                pred_df["actual"].astype(int)
            )
            pred_df["predicted_label"] = label_encoder.inverse_transform(
                pred_df["predicted"].astype(int)
            )

        prediction_tables[model_name] = pred_df
        fitted_models[model_name] = model

        if primary_score > best_score:
            best_score = primary_score
            best_model_name = model_name

    comparison_df = pd.DataFrame(comparison_rows)

    if task_type == "classification":
        sort_col = "f1_weighted"
    else:
        sort_col = "r2"

    comparison_df = comparison_df.sort_values(
        by=sort_col,
        ascending=False,
    ).reset_index(drop=True)

    best_predictions_df = prediction_tables[best_model_name]

    confusion_df = None

    if task_type == "classification":
        if label_encoder is not None:
            labels = list(label_encoder.classes_)
            y_true_labels = best_predictions_df["actual_label"]
            y_pred_labels = best_predictions_df["predicted_label"]
        else:
            labels = sorted(np.unique(y_test))
            y_true_labels = best_predictions_df["actual"]
            y_pred_labels = best_predictions_df["predicted"]

        cm = confusion_matrix(
            y_true_labels,
            y_pred_labels,
            labels=labels,
        )

        confusion_df = pd.DataFrame(
            cm,
            index=[f"actual_{label}" for label in labels],
            columns=[f"predicted_{label}" for label in labels],
        )

    report = {
        "target_column": target_column,
        "task_type": task_type,
        "best_model_name": best_model_name,
        "evaluation_mode": evaluation_mode,
        "n_samples_used": int(len(X)),
        "n_features_used": int(len(used_feature_columns)),
        "feature_columns": used_feature_columns,
        "warnings": warnings,
    }

    return {
        "comparison_df": comparison_df,
        "predictions_df": best_predictions_df,
        "confusion_df": confusion_df,
        "report": report,
    }


def save_modeling_outputs(
    comparison_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    output_dir: str | Path,
    target_column: str,
    confusion_df: pd.DataFrame | None = None,
) -> dict:
    """
    Save modeling outputs.
    """
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = output_dir / f"model_comparison_{target_column}.csv"
    predictions_path = output_dir / f"predictions_{target_column}.csv"

    comparison_df.to_csv(comparison_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)

    confusion_path = None

    if confusion_df is not None:
        confusion_path = output_dir / f"confusion_matrix_{target_column}.csv"
        confusion_df.to_csv(confusion_path)

    return {
        "comparison_path": comparison_path,
        "predictions_path": predictions_path,
        "confusion_path": confusion_path,
    }