from __future__ import annotations

import argparse
from pathlib import Path

from spectraflow.dataset_importer import import_dataset_to_spectraflow


def parse_extensions(value: str | None):
    if value is None or value.strip() == "":
        return None

    extensions = set()

    for item in value.split(","):
        item = item.strip().lower()

        if not item:
            continue

        if not item.startswith("."):
            item = f".{item}"

        extensions.add(item)

    return extensions


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Universal SpectraFlow AI dataset importer. "
            "Converts supported HSI array formats into SpectraFlow-compatible ENVI .hdr datasets."
        )
    )

    parser.add_argument(
        "--input-root",
        required=True,
        help="Folder containing source HSI files.",
    )

    parser.add_argument(
        "--output-root",
        required=True,
        help="Output folder for SpectraFlow-compatible converted dataset.",
    )

    parser.add_argument(
        "--extensions",
        default=".npy,.npz,.mat",
        help="Comma-separated file extensions to import. Default: .npy,.npz,.mat",
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional max number of files to import for testing.",
    )

    parser.add_argument(
        "--spectral-axis",
        choices=["auto", "first", "middle", "last"],
        default="auto",
        help="Which axis is spectral before conversion. Default: auto.",
    )

    parser.add_argument(
        "--expected-bands",
        type=int,
        default=None,
        help="Optional expected number of spectral bands to improve auto orientation detection.",
    )

    parser.add_argument(
        "--wavelength-start",
        type=float,
        default=None,
        help="Optional starting wavelength in nm.",
    )

    parser.add_argument(
        "--wavelength-end",
        type=float,
        default=None,
        help="Optional ending wavelength in nm.",
    )

    parser.add_argument(
        "--wavelength-file",
        default=None,
        help="Optional CSV/TXT file containing one wavelength column/list.",
    )

    parser.add_argument(
        "--array-key",
        default=None,
        help="Optional array key for .npz or .mat files.",
    )

    parser.add_argument(
        "--no-label-from-parent",
        action="store_true",
        help="Disable class label inference from parent folder.",
    )

    parser.add_argument(
        "--label-parent-level",
        type=int,
        default=1,
        help="Parent level to infer class label from. 1=immediate parent.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing converted ENVI files.",
    )

    args = parser.parse_args()

    result = import_dataset_to_spectraflow(
        input_root=args.input_root,
        output_root=args.output_root,
        extensions=parse_extensions(args.extensions),
        max_files=args.max_files,
        spectral_axis=args.spectral_axis,
        expected_bands=args.expected_bands,
        wavelength_start=args.wavelength_start,
        wavelength_end=args.wavelength_end,
        wavelength_file=args.wavelength_file,
        array_key=args.array_key,
        label_from_parent=not args.no_label_from_parent,
        label_parent_level=args.label_parent_level,
        overwrite=args.overwrite,
    )

    print()
    print("SpectraFlow import complete.")
    print(f"Input root: {result['input_root']}")
    print(f"Output root: {result['output_root']}")
    print(f"ENVI samples root: {result['envi_samples_root']}")
    print(f"Summary CSV: {result['summary_path']}")
    print(f"Labels CSV: {result['labels_path']}")
    print(f"Total files found: {result['total_files']}")
    print(f"Converted: {result['converted_count']}")
    print(f"Failed: {result['failed_count']}")

    if result["failed_count"] > 0:
        print()
        print("Some files failed. Check the import summary CSV.")


if __name__ == "__main__":
    main()