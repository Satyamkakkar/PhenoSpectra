from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from spectral.io import envi


SUPPORTED_ARRAY_EXTENSIONS = {".npy", ".npz", ".mat"}


def sanitize_name(value: str) -> str:
    value = str(value).strip().lower()
    value = value.replace(" ", "_")
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def unique_sample_id(base_id: str, used_ids: set[str]) -> str:
    sample_id = sanitize_name(base_id)
    original = sample_id
    counter = 2

    while sample_id in used_ids:
        sample_id = f"{original}_{counter}"
        counter += 1

    used_ids.add(sample_id)
    return sample_id


def infer_label_from_parent(path: Path, parent_level: int = 1) -> str:
    """
    parent_level=1 means immediate parent folder.
    parent_level=2 means grandparent folder.
    """
    try:
        return sanitize_name(path.parents[parent_level - 1].name)
    except Exception:
        return "unknown"


def find_supported_files(
    input_root: str | Path,
    extensions: set[str] | None = None,
) -> list[Path]:
    input_root = Path(input_root).expanduser().resolve()

    if extensions is None:
        extensions = SUPPORTED_ARRAY_EXTENSIONS

    files = []

    for ext in extensions:
        files.extend(input_root.rglob(f"*{ext}"))

    return sorted(files)

def extract_first_3d_numeric_array(obj, source_note: str = "object", depth: int = 0):
    """
    Extract the first 3D numeric array from:
    - normal numpy array
    - object numpy array
    - dict
    - list/tuple

    This helps with .npy files saved as pickled Python objects.
    """
    if depth > 8:
        raise ValueError("Could not find 3D numeric array; maximum object nesting reached.")

    if isinstance(obj, np.ndarray):
        if obj.ndim == 3 and np.issubdtype(obj.dtype, np.number):
            return obj, source_note

        if obj.dtype == object:
            for item in obj.flat:
                try:
                    return extract_first_3d_numeric_array(
                        item,
                        source_note=f"{source_note}:object_array",
                        depth=depth + 1,
                    )
                except Exception:
                    continue

        raise ValueError(
            f"No 3D numeric array found in numpy array with shape={obj.shape}, dtype={obj.dtype}"
        )

    if isinstance(obj, dict):
        for key, value in obj.items():
            try:
                return extract_first_3d_numeric_array(
                    value,
                    source_note=f"{source_note}:dict_key={key}",
                    depth=depth + 1,
                )
            except Exception:
                continue

        raise ValueError("No 3D numeric array found inside dictionary object.")

    if isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            try:
                return extract_first_3d_numeric_array(
                    value,
                    source_note=f"{source_note}:list_index={i}",
                    depth=depth + 1,
                )
            except Exception:
                continue

        raise ValueError("No 3D numeric array found inside list/tuple object.")

    raise ValueError(f"Unsupported object type while searching for cube: {type(obj)}")


def load_npy_cube(path: Path, allow_pickle: bool = False) -> tuple[np.ndarray, str]:
    try:
        obj = np.load(path, allow_pickle=allow_pickle)
    except ValueError as error:
        if "pickled" in str(error).lower() and not allow_pickle:
            raise ValueError(
                f"{path.name} appears to contain pickled/object data. "
                "If this is a trusted dataset, enable allow_pickle=True."
            ) from error
        raise

    arr, note = extract_first_3d_numeric_array(
        obj,
        source_note=f"npy:allow_pickle={allow_pickle}",
    )

    return arr, note



def load_npz_cube(
    path: Path,
    array_key: str | None = None,
    allow_pickle: bool = False,
) -> tuple[np.ndarray, str]:
    data = np.load(path, allow_pickle=allow_pickle)

    if array_key is not None:
        if array_key not in data:
            raise KeyError(f"Array key `{array_key}` not found in {path}")

        arr, note = extract_first_3d_numeric_array(
            data[array_key],
            source_note=f"npz:{array_key}:allow_pickle={allow_pickle}",
        )

        return arr, note

    for key in data.files:
        try:
            arr, note = extract_first_3d_numeric_array(
                data[key],
                source_note=f"npz:{key}:allow_pickle={allow_pickle}",
            )
            return arr, note
        except Exception:
            continue

    raise ValueError(f"No 3D numeric array found inside {path}")



def load_mat_cube(path: Path, array_key: str | None = None) -> tuple[np.ndarray, str]:
    data = loadmat(path)

    if array_key is not None:
        if array_key not in data:
            raise KeyError(f"Array key `{array_key}` not found in {path}")
        arr = data[array_key]
        return arr, f"mat:{array_key}"

    for key, value in data.items():
        if key.startswith("__"):
            continue

        if isinstance(value, np.ndarray) and value.ndim == 3:
            return value, f"mat:{key}"

    raise ValueError(f"No 3D numeric array found inside {path}")


def load_any_array_cube(
    path: str | Path,
    array_key: str | None = None,
    allow_pickle: bool = False,
) -> tuple[np.ndarray, str]:
    path = Path(path).expanduser().resolve()
    suffix = path.suffix.lower()

    if suffix == ".npy":
        return load_npy_cube(path, allow_pickle=allow_pickle)

    if suffix == ".npz":
        return load_npz_cube(
            path,
            array_key=array_key,
            allow_pickle=allow_pickle,
        )

    if suffix == ".mat":
        return load_mat_cube(path, array_key=array_key)

    raise ValueError(f"Unsupported file type: {suffix}")


def standardize_cube_orientation(
    arr: np.ndarray,
    spectral_axis: str = "auto",
    expected_bands: int | None = None,
) -> tuple[np.ndarray, str]:
    """
    Convert cube to rows x cols x bands.

    spectral_axis:
    - auto
    - first
    - middle
    - last
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr.shape}")

    spectral_axis = spectral_axis.lower()

    if spectral_axis == "first":
        return np.transpose(arr, (1, 2, 0)), "spectral axis first → rows_cols_bands"

    if spectral_axis == "middle":
        return np.transpose(arr, (0, 2, 1)), "spectral axis middle → rows_cols_bands"

    if spectral_axis == "last":
        return arr, "spectral axis last → rows_cols_bands"

    if spectral_axis != "auto":
        raise ValueError("spectral_axis must be auto, first, middle, or last")

    shape = arr.shape

    if expected_bands is not None:
        matching_axes = [
            axis for axis, size in enumerate(shape)
            if int(size) == int(expected_bands)
        ]

        if len(matching_axes) == 1:
            axis = matching_axes[0]

            if axis == 0:
                return np.transpose(arr, (1, 2, 0)), (
                    f"auto: axis 0 matched expected_bands={expected_bands}"
                )

            if axis == 1:
                return np.transpose(arr, (0, 2, 1)), (
                    f"auto: axis 1 matched expected_bands={expected_bands}"
                )

            return arr, f"auto: axis 2 matched expected_bands={expected_bands}"

    # General HSI heuristic:
    # spectral dimension is usually the smallest dimension and often <= 512.
    plausible_axes = [
        axis for axis, size in enumerate(shape)
        if 4 <= int(size) <= 512
    ]

    if len(plausible_axes) > 0:
        axis = min(plausible_axes, key=lambda ax: shape[ax])

        if axis == 0:
            return np.transpose(arr, (1, 2, 0)), (
                f"auto: chose smallest plausible spectral axis 0 from shape {shape}"
            )

        if axis == 1:
            return np.transpose(arr, (0, 2, 1)), (
                f"auto: chose smallest plausible spectral axis 1 from shape {shape}"
            )

        return arr, f"auto: chose smallest plausible spectral axis 2 from shape {shape}"

    # Fallback
    return arr, f"auto fallback: assumed last axis is spectral from shape {shape}"


def load_wavelengths_from_file(path: str | Path) -> list[float]:
    path = Path(path).expanduser().resolve()

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)

        numeric_cols = [
            col for col in df.columns
            if pd.api.types.is_numeric_dtype(df[col])
        ]

        if len(numeric_cols) == 0:
            raise ValueError(f"No numeric wavelength column found in {path}")

        values = df[numeric_cols[0]].dropna().astype(float).tolist()
        return values

    values = []

    for line in path.read_text().splitlines():
        line = line.strip()

        if not line:
            continue

        parts = re.split(r"[,\s]+", line)

        for part in parts:
            try:
                values.append(float(part))
            except Exception:
                pass

    if len(values) == 0:
        raise ValueError(f"No numeric wavelengths found in {path}")

    return values


def make_wavelengths(
    n_bands: int,
    wavelength_start: float | None = None,
    wavelength_end: float | None = None,
    wavelength_file: str | Path | None = None,
) -> list[float] | None:
    if wavelength_file is not None:
        wavelengths = load_wavelengths_from_file(wavelength_file)

        if len(wavelengths) != n_bands:
            raise ValueError(
                f"Wavelength file has {len(wavelengths)} values, "
                f"but cube has {n_bands} bands."
            )

        return [round(float(w), 4) for w in wavelengths]

    if wavelength_start is not None and wavelength_end is not None:
        return (
            np.linspace(
                float(wavelength_start),
                float(wavelength_end),
                int(n_bands),
            )
            .round(4)
            .tolist()
        )

    return None


def save_cube_as_envi(
    cube: np.ndarray,
    hdr_path: str | Path,
    wavelengths: list[float] | None = None,
    metadata_extra: dict | None = None,
    overwrite: bool = False,
) -> Path:
    hdr_path = Path(hdr_path).expanduser().resolve()
    hdr_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "description": f"Converted by SpectraFlow AI importer: {hdr_path.stem}",
    }

    if wavelengths is not None:
        metadata["wavelength"] = wavelengths
        metadata["wavelength units"] = "Nanometers"

    if metadata_extra is not None:
        for key, value in metadata_extra.items():
            metadata[str(key)] = str(value)

    cube = cube.astype(np.float32, copy=False)

    envi.save_image(
        str(hdr_path),
        cube,
        dtype=np.float32,
        interleave="bil",
        metadata=metadata,
        force=overwrite,
    )

    return hdr_path


def convert_array_file_to_envi(
    source_path: str | Path,
    output_root: str | Path,
    used_sample_ids: set[str],
    spectral_axis: str = "auto",
    expected_bands: int | None = None,
    wavelength_start: float | None = None,
    wavelength_end: float | None = None,
    wavelength_file: str | Path | None = None,
    array_key: str | None = None,
    label_from_parent: bool = True,
    label_parent_level: int = 1,
    overwrite: bool = False,
    allow_pickle: bool = False,
) -> dict:
    source_path = Path(source_path).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()

    class_label = (
        infer_label_from_parent(source_path, parent_level=label_parent_level)
        if label_from_parent
        else "unknown"
    )

    base_id = f"{class_label}_{source_path.stem}" if class_label != "unknown" else source_path.stem
    sample_id = unique_sample_id(base_id, used_sample_ids)

    arr, loader_note = load_any_array_cube(
    source_path,
    array_key=array_key,
    allow_pickle=allow_pickle,
)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D cube, got shape {arr.shape}")

    cube, orientation_note = standardize_cube_orientation(
        arr,
        spectral_axis=spectral_axis,
        expected_bands=expected_bands,
    )

    rows, cols, bands = cube.shape

    wavelengths = make_wavelengths(
        n_bands=bands,
        wavelength_start=wavelength_start,
        wavelength_end=wavelength_end,
        wavelength_file=wavelength_file,
    )

    sample_dir = output_root / "envi_samples" / sample_id
    hdr_path = sample_dir / f"{sample_id}.hdr"

    metadata_extra = {
        "source file": str(source_path),
        "source extension": source_path.suffix.lower(),
        "loader note": loader_note,
        "orientation note": orientation_note,
        "class label": class_label,
    }

    save_cube_as_envi(
        cube=cube,
        hdr_path=hdr_path,
        wavelengths=wavelengths,
        metadata_extra=metadata_extra,
        overwrite=overwrite,
    )

    return {
        "sample_id": sample_id,
        "class_label": class_label,
        "source_file": str(source_path),
        "source_extension": source_path.suffix.lower(),
        "converted_hdr": str(hdr_path),
        "rows": rows,
        "cols": cols,
        "bands": bands,
        "loader_note": loader_note,
        "orientation_note": orientation_note,
        "has_wavelengths": wavelengths is not None,
        "wavelength_start": wavelengths[0] if wavelengths is not None else None,
        "wavelength_end": wavelengths[-1] if wavelengths is not None else None,
        "status": "converted",
        "error": None,
    }


def import_dataset_to_spectraflow(
    input_root: str | Path,
    output_root: str | Path,
    extensions: set[str] | None = None,
    max_files: int | None = None,
    spectral_axis: str = "auto",
    expected_bands: int | None = None,
    wavelength_start: float | None = None,
    wavelength_end: float | None = None,
    wavelength_file: str | Path | None = None,
    array_key: str | None = None,
    label_from_parent: bool = True,
    label_parent_level: int = 1,
    overwrite: bool = False,
    allow_pickle: bool = False,
) -> dict:
    input_root = Path(input_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    files = find_supported_files(
        input_root=input_root,
        extensions=extensions,
    )

    if max_files is not None:
        files = files[: int(max_files)]

    rows = []
    used_sample_ids = set()

    for source_path in files:
        try:
            row = convert_array_file_to_envi(
                source_path=source_path,
                output_root=output_root,
                used_sample_ids=used_sample_ids,
                spectral_axis=spectral_axis,
                expected_bands=expected_bands,
                wavelength_start=wavelength_start,
                wavelength_end=wavelength_end,
                wavelength_file=wavelength_file,
                array_key=array_key,
                label_from_parent=label_from_parent,
                label_parent_level=label_parent_level,
                overwrite=overwrite,
                allow_pickle=allow_pickle,
            )

        except Exception as error:
            row = {
                "sample_id": sanitize_name(source_path.stem),
                "class_label": (
                    infer_label_from_parent(source_path, parent_level=label_parent_level)
                    if label_from_parent
                    else "unknown"
                ),
                "source_file": str(source_path),
                "source_extension": source_path.suffix.lower(),
                "converted_hdr": None,
                "status": "failed",
                "error": str(error),
            }

        rows.append(row)

    summary_df = pd.DataFrame(rows)

    summary_path = output_root / "spectraflow_import_summary.csv"
    labels_path = output_root / "spectraflow_import_labels.csv"

    summary_df.to_csv(summary_path, index=False)

    converted_df = summary_df[summary_df["status"] == "converted"].copy()

    label_columns = [
        col for col in [
            "sample_id",
            "class_label",
            "source_file",
            "source_extension",
            "converted_hdr",
            "rows",
            "cols",
            "bands",
        ]
        if col in converted_df.columns
    ]

    labels_df = converted_df[label_columns].copy()
    labels_df.to_csv(labels_path, index=False)

    return {
        "input_root": input_root,
        "output_root": output_root,
        "envi_samples_root": output_root / "envi_samples",
        "summary_df": summary_df,
        "labels_df": labels_df,
        "summary_path": summary_path,
        "labels_path": labels_path,
        "total_files": len(files),
        "converted_count": int((summary_df["status"] == "converted").sum())
        if not summary_df.empty
        else 0,
        "failed_count": int((summary_df["status"] == "failed").sum())
        if not summary_df.empty
        else 0,
    }