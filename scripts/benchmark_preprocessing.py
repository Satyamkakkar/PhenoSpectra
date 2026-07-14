from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from spectraflow.preprocessing import preprocess_spectrum_dataframe


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark spectral preprocessing on extracted mean spectrum."
    )

    parser.add_argument(
        "--spectrum-csv",
        required=True,
        help="Path to masked_mean_std_spectrum.csv from segmentation benchmark.",
    )

    parser.add_argument(
        "--intensity-column",
        default="mean_intensity",
        help="Column to preprocess. Default: mean_intensity.",
    )

    parser.add_argument(
        "--window-length",
        type=int,
        default=11,
        help="Savitzky-Golay window length. Must be odd.",
    )

    parser.add_argument(
        "--polyorder",
        type=int,
        default=2,
        help="Savitzky-Golay polynomial order.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "data" / "outputs" / f"preprocessing_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n======================================")
    print("SpectraFlow AI — Phase 3 Preprocessing Benchmark")
    print("======================================\n")

    print(f"Input spectrum CSV: {args.spectrum_csv}")
    print(f"Intensity column: {args.intensity_column}")
    print(f"SavGol window length: {args.window_length}")
    print(f"SavGol polyorder: {args.polyorder}")

    df = pd.read_csv(args.spectrum_csv)

    print("\nInput columns:")
    for col in df.columns:
        print(f"  {col}")

    processed_df = preprocess_spectrum_dataframe(
        df=df,
        intensity_column=args.intensity_column,
        methods=[
            "raw",
            "savgol",
            "snv",
            "msc",
            "first_derivative",
            "second_derivative",
            "minmax",
            "area",
        ],
        window_length=args.window_length,
        polyorder=args.polyorder,
    )

    output_csv = output_dir / "preprocessed_spectrum.csv"
    processed_df.to_csv(output_csv, index=False)

    if "wavelength_nm" in processed_df.columns:
        x_col = "wavelength_nm"
        x_label = "Wavelength (nm)"
    else:
        x_col = "band_index"
        x_label = "Band index"

    # Plot 1: Raw vs SavGol
    plot_raw_savgol = output_dir / "raw_vs_savgol.png"
    plt.figure(figsize=(10, 4))
    plt.plot(processed_df[x_col], processed_df["raw"], label="Raw")
    plt.plot(processed_df[x_col], processed_df["savgol"], label="SavGol")
    plt.xlabel(x_label)
    plt.ylabel("Intensity / reflectance")
    plt.title("Raw vs Savitzky-Golay smoothed spectrum")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_raw_savgol, dpi=200)
    plt.close()

    # Plot 2: SNV, MSC, MinMax
    plot_scaled = output_dir / "snv_msc_minmax.png"
    plt.figure(figsize=(10, 4))
    plt.plot(processed_df[x_col], processed_df["snv"], label="SNV")
    plt.plot(processed_df[x_col], processed_df["msc"], label="MSC")
    plt.plot(processed_df[x_col], processed_df["minmax"], label="MinMax")
    plt.xlabel(x_label)
    plt.ylabel("Preprocessed value")
    plt.title("SNV vs MSC vs MinMax")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_scaled, dpi=200)
    plt.close()

    # Plot 3: Derivatives
    plot_derivatives = output_dir / "derivatives.png"
    plt.figure(figsize=(10, 4))
    plt.plot(
        processed_df[x_col],
        processed_df["first_derivative"],
        label="First derivative",
    )
    plt.plot(
        processed_df[x_col],
        processed_df["second_derivative"],
        label="Second derivative",
    )
    plt.xlabel(x_label)
    plt.ylabel("Derivative value")
    plt.title("Savitzky-Golay derivatives")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_derivatives, dpi=200)
    plt.close()

    print("\nSaved outputs:")
    print(f"  CSV: {output_csv}")
    print(f"  Plot: {plot_raw_savgol}")
    print(f"  Plot: {plot_scaled}")
    print(f"  Plot: {plot_derivatives}")

    print("\n======================================")
    print("Preprocessing benchmark completed successfully.")
    print(f"Outputs saved in: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()