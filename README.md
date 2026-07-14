# SpectraFlow AI

SpectraFlow AI is an AI-assisted hyperspectral imaging workflow platform for agricultural machine learning experiments.

## Current Stage

Phase 0 / Phase 1:

- Open ENVI hyperspectral cubes
- Read metadata safely
- Preview selected bands
- Create pseudo-RGB images
- Plot pixel spectra
- Benchmark memory usage

## Design Principle

The core hyperspectral engine is separate from the GUI.

This allows the project to grow from:

1. Python backend
2. Streamlit local app
3. Experiment platform
4. LLM-assisted interpretation system

without rewriting the core code.

## Running the Benchmark

```bash
python scripts/benchmark_single_cube.py --hdr "/path/to/file.hdr"