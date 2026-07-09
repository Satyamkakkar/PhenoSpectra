from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

# Make sure project root is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from spectraflow.io import (
    open_hsi,
    cube_summary,
    choose_default_rgb_bands,
    read_band,
    read_pixel_spectrum,
)
from spectraflow.visualization import normalize_for_display, make_pseudo_rgb
from spectraflow.utils import get_memory_mb


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark one ENVI hyperspectral cube safely."
    )

    parser.add_argument(
        "--hdr",
        required=True,
        help="Path to ENVI .hdr file.",
    )

    parser.add_argument(
        "--band",
        type=int,
        default=None,
        help="Band index to preview. If not provided, middle band is used.",
    )

    parser.add_argument(
        "--rgb",
        nargs=3,
        type=int,
        default=None,
        metavar=("R_BAND", "G_BAND", "B_BAND"),
        help="Three band indices for pseudo-RGB.",
    )

    parser.add_argument(
        "--row",
        type=int,
        default=None,
        help="Pixel row for spectrum. If not provided, center row is used.",
    )

    parser.add_argument(
        "--col",
        type=int,
        default=None,
        help="Pixel column for spectrum. If not provided, center column is used.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = PROJECT_ROOT / "data" / "outputs" / f"benchmark_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n======================================")
    print("SpectraFlow AI — Phase 0 Benchmark")
    print("======================================\n")

    print(f"Input HDR: {args.hdr}")
    print(f"Initial memory: {get_memory_mb():.2f} MB\n")

    print("[1] Opening HSI cube...")
    cube = open_hsi(args.hdr)
    summary = cube_summary(cube)

    print("\nCube summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    rows, cols, bands = cube.shape

    print(f"\nMemory after opening metadata: {get_memory_mb():.2f} MB")
    print(
        "\nImportant: opening metadata should not load the full cube into memory."
    )

    print("\n[2] Reading one band...")
    if args.band is None:
        selected_band = bands // 2
    else:
        selected_band = args.band

    band = read_band(cube, selected_band)
    band_norm = normalize_for_display(band)

    band_path = output_dir / f"band_{selected_band}.png"
    plt.imsave(band_path, band_norm, cmap="gray")

    print(f"  Selected band: {selected_band}")
    print(f"  Band shape: {band.shape}")
    print(f"  Saved band preview: {band_path}")
    print(f"  Memory after band read: {get_memory_mb():.2f} MB")

    print("\n[3] Creating pseudo-RGB preview...")
    if args.rgb is None:
        rgb_bands = choose_default_rgb_bands(cube)
    else:
        rgb_bands = tuple(args.rgb)

    rgb = make_pseudo_rgb(cube, rgb_bands)

    rgb_path = output_dir / "pseudo_rgb.png"
    plt.imsave(rgb_path, rgb)

    print(f"  RGB bands: {rgb_bands}")
    print(f"  RGB shape: {rgb.shape}")
    print(f"  Saved pseudo-RGB: {rgb_path}")
    print(f"  Memory after RGB: {get_memory_mb():.2f} MB")

    print("\n[4] Reading one pixel spectrum...")
    row = args.row if args.row is not None else rows // 2
    col = args.col if args.col is not None else cols // 2

    spectrum = read_pixel_spectrum(cube, row, col)

    if cube.wavelengths is not None and len(cube.wavelengths) == len(spectrum):
        x_values = cube.wavelengths
        x_label = "Wavelength (nm)"
        spectrum_df = pd.DataFrame(
            {
                "wavelength_nm": x_values,
                "intensity": spectrum,
            }
        )
    else:
        x_values = range(len(spectrum))
        x_label = "Band index"
        spectrum_df = pd.DataFrame(
            {
                "band_index": list(x_values),
                "intensity": spectrum,
            }
        )

    spectrum_csv_path = output_dir / f"spectrum_row{row}_col{col}.csv"
    spectrum_df.to_csv(spectrum_csv_path, index=False)

    spectrum_plot_path = output_dir / f"spectrum_row{row}_col{col}.png"
    plt.figure(figsize=(10, 4))
    plt.plot(x_values, spectrum)
    plt.xlabel(x_label)
    plt.ylabel("Intensity")
    plt.title(f"Pixel spectrum: row={row}, col={col}")
    plt.tight_layout()
    plt.savefig(spectrum_plot_path, dpi=200)
    plt.close()

    print(f"  Pixel: row={row}, col={col}")
    print(f"  Spectrum length: {len(spectrum)}")
    print(f"  Saved spectrum CSV: {spectrum_csv_path}")
    print(f"  Saved spectrum plot: {spectrum_plot_path}")
    print(f"  Final memory: {get_memory_mb():.2f} MB")

    print("\n======================================")
    print("Benchmark completed successfully.")
    print(f"Outputs saved in: {output_dir}")
    print("======================================\n")


if __name__ == "__main__":
    main()