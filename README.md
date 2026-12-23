# PhenoSpectra

**Reflectance to Results | An Integrated Hyperspectral Imaging and Machine Learning Platform**

PhenoSpectra is a Python-based graphical application developed to simplify hyperspectral image analysis for agricultural research. It integrates commonly used image processing, spectral analysis, feature extraction, and machine learning operations into a single interactive workflow.

The platform was developed to reduce the need for separate scripts at different stages of hyperspectral data analysis, allowing researchers to process datasets, visualize intermediate results, and evaluate predictive models through a browser-based interface.

## Key Features

### 1. Hyperspectral Dataset Loading
- Supports ENVI hyperspectral image files (`.hdr` with associated binary data).
- Provides import and standardization options for NumPy (`.npy`, `.npz`) and MATLAB (`.mat`) datasets.
- Extracts image dimensions, spectral bands, wavelength information, and available metadata.
- Supports both raw image cubes and previously calibrated datasets.

### 2. Image Visualization and Segmentation
- Visualize individual spectral bands as grayscale images.
- Generate pseudo-RGB images using selected spectral bands.
- Perform optional white- and dark-reference calibration.
- Apply Otsu or manually selected intensity thresholds for segmentation.
- Refine segmentation masks using morphological operations.
- Preview segmentation masks and overlays before batch processing.

### 3. Spectral Preprocessing
- Savitzky–Golay smoothing.
- Standard Normal Variate (SNV).
- Multiplicative Scatter Correction (MSC).
- Interactive spectral visualization to inspect preprocessing effects.

### 4. Heatmap Studio
- Generate spatial heatmaps using selected hyperspectral wavelengths.
- Visualize vegetation indices, including NDVI, GNDVI, and NDRE, when the required wavelengths are available.
- Examine spatial variations within segmented regions.

### 5. Batch Processing and Feature Extraction
- Process multiple hyperspectral images using selected processing configurations.
- Extract mean spectral responses and statistical spectral features.
- Generate structured feature tables for machine learning.
- Export extracted features in CSV format.

### 6. Label Management and Feature Selection
- Associate extracted features with experimental labels using sample identifiers.
- Prepare datasets for classification and regression.
- Explore informative spectral features.
- Support supervised feature selection within the training pipeline to reduce data leakage.

### 7. Machine Learning
- Train and compare models such as Random Forest, Support Vector Machines, and Logistic Regression.
- Support classification and regression workflows.
- Perform training/holdout splitting and cross-validation.
- Evaluate models using classification or regression metrics.
- Generate confusion matrices and prediction summaries.

### 8. Results and AI-Assisted Interpretation
- Visualize extracted spectra and model evaluation results.
- Export analytical outputs and trained models.
- Generate structured analysis context for optional AI-assisted scientific interpretation.
- Support manual LLM interpretation and optional API-based workflows.

AI-generated interpretations require independent scientific review.

## PhenoSpectra Workflow

```text
Hyperspectral Dataset
        |
        v
Dataset Loading and Preparation
        |
        v
Image Visualization and Calibration
        |
        v
Image Segmentation
        |
        v
Spectral Preprocessing
        |
        v
Batch Processing and Feature Extraction
        |
        v
Label Management and Feature Selection
        |
        v
Machine Learning and Model Evaluation
        |
        v
Results, Visualization, and Downloads
        |
        v
Optional AI-Assisted Interpretation
```

Heatmap Studio is available as an additional visualization module.

## Technology Stack

PhenoSpectra is developed using:

- **Python:** Core programming language.
- **Streamlit:** Interactive graphical interface.
- **Spectral Python:** Hyperspectral image reading and handling.
- **NumPy and Pandas:** Numerical computing and dataset management.
- **OpenCV and scikit-image:** Image processing and segmentation.
- **SciPy:** Spectral preprocessing.
- **scikit-learn:** Machine learning and model evaluation.
- **Matplotlib and Plotly:** Data visualization.

The graphical interface and underlying processing functions are organized into separate modules to support maintenance and future development.

## Installation and Setup

### Requirements

- Python (3.11 or 3.12 recommended)
- Git
- Compatible operating system: macOS or Windows

### Step 1. Clone the repository

```bash
git clone https://github.com/Satyamkakkar/PhenoSpectra.git
cd PhenoSpectra
```

### Step 2. Create a virtual environment

**macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### Step 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4. Launch PhenoSpectra

```bash
python -m streamlit run app.py
```

Once launched, the application should open in your default browser.

If it does not open automatically, navigate to:

http://localhost:8501

## Getting Started

1. Open **Dataset Loader** and select a supported hyperspectral dataset.
2. Prepare the dataset and verify its spectral metadata.
3. Open **Preview and Segmentation** to inspect the image, configure calibration if required, and select segmentation settings.
4. Use **Heatmap Studio** for optional spectral or vegetation-index visualization.
5. Open **Batch Processing** to extract spectral features from multiple images.
6. Use **Label Manager** to associate feature tables with corresponding sample labels.
7. Explore available feature representations and train models through **Modeling Studio**.
8. Open **Results and Downloads** to examine performance metrics, spectral visualizations, and analytical outputs.

Users should verify calibration and segmentation quality before interpreting spectral features or model predictions.

## Example Applications

PhenoSpectra has been evaluated using agricultural hyperspectral datasets, including:

**Soybean Sudden Death Syndrome**

- Hyperspectral images acquired using a Specim IQ camera.
- Binary classification of control and inoculated soybean plants.
- Spectral and vegetation-index feature analysis.

**WeedCube**

- Publicly available agricultural hyperspectral dataset.
- Multiclass classification of crop and weed species.
- Mean spectral feature extraction and machine learning evaluation.

These examples demonstrate the implemented processing and classification workflow. They do not establish generalization to all sensors, datasets, or acquisition conditions.

## Current Limitations and Future Development

PhenoSpectra is a functional research software prototype. Further development priorities include:

- Expanding compatibility with additional hyperspectral sensors.
- Strengthening calibration and data-quality validation.
- Supporting individual-object and pixel-level analytical workflows.
- Improving processing efficiency for large datasets.
- Conducting broader software testing and usability evaluation.

## Data Availability

Hyperspectral datasets are not included in this repository. Users must provide their own compatible datasets or obtain publicly available datasets from their respective sources.

## Developer

**Satyam Kakkar**

M.S. Agricultural and Biosystems Engineering  
North Dakota State University

Research interests: Hyperspectral Imaging, Computer Vision, Machine Learning, Agricultural Phenotyping, and Precision Agriculture.

## Project Status

PhenoSpectra is an actively developed research software platform with implemented hyperspectral processing, feature extraction, machine learning, and visualization workflows.
