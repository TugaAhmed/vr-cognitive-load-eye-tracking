# Assessing Intrinsic Cognitive Load in Virtual Reality Using Eye-Tracking

## Overview

This repository contains the implementation of a complete machine/deep learning pipeline for assessing **intrinsic cognitive load (ICL) in immersive virtual reality (VR) environments using eye-tracking data**.

The proposed pipeline covers the complete workflow, from raw eye-tracking data preprocessing and feature extraction to machine learning and deep learning model development and evaluation.

## Research Contributions

The main contributions of this research include:

1. **A non-intrusive framework for cognitive load assessment:** A practical approach to estimating intrinsic cognitive load using eye-tracking data without requiring additional physiological sensors.

2. **Three VR experimental tasks:** Development of three tasks targeting memory, reasoning, and attention, addressing the limitations of approaches that investigate cognitive load using a single task.

3. **A novel eye-tracking dataset:** Collection and preparation of synchronized gaze and task-performance data across different cognitive functions and progressively increasing task difficulty levels.

4. **A comprehensive machine learning pipeline:** Implementation and evaluation of traditional machine learning and deep learning approaches for gaze-based cognitive load classification.

## Dataset

The dataset contains eye-tracking recordings and corresponding task-performance information collected during the three VR tasks.

- **Participants:** 33 participants in the final dataset.
- **Eye-tracking hardware:** HTC VIVE with Tobii VR Retrofit.
- **Sampling frequency:** Approximately 90 Hz.
- **Tasks:** Restorer, FormFusion, and ColorCraze.
- **Data:** Raw gaze recordings, task-performance information, processed eye-tracking recordings, and extracted features.

The dataset is publicly available on Hugging Face:

**[VR Cognitive Load Eye-Tracking Dataset](https://huggingface.co/datasets/TugaYousif/VR_Cognitive_Load_EyeTracking_Dataset/tree/main)**

For a detailed description of the dataset, its variables, collection protocol, and ethical considerations, please refer to the dataset card.

## VR Task Implementations
The three VR tasks were inspired by cognitive training exercises available in the [NeuroNation](https://www.neuronation.com/) app. They were adapted and implemented in a virtual reality environment to target distinct cognitive functions: memory (Restorer), reasoning (FormFusion), and attention (ColorCraze).

The three experimental tasks were developed in Unity. Their implementations are available in the following repositories:

| Task | Cognitive function | Unity implementation |
|---|---|---|
| Restorer | Memory | [GitHub Repository](https://github.com/TugaAhmed/MemoryTask) |
| FormFusion | Reasoning | [GitHub Repository](https://github.com/TugaAhmed/ReasoningTask) |
| ColorCraze | Attention | [GitHub Repository](https://github.com/TugaAhmed/AttentionTask) |

## Complete Pipeline

This repository implements the complete data processing and modelling workflow, including eye-tracking data quality assessment, preprocessing, feature extraction, and machine learning and deep learning experiments.

### 1. Data Preprocessing

#### 1.1. Data Quality Assessment and Trial Filtering

Quality assessment is performed to identify unreliable recordings and remove trials that do not satisfy the predefined data quality criteria.


#### 1.2. Interpolation

Missing or invalid gaze samples are handled through linear interpolation to obtain continuous eye-tracking time series.

#### 1.3. Low-Pass Filtering

A low-pass filter is applied to the interpolated gaze signals to reduce high-frequency noise and obtain smoother eye-tracking signals for subsequent analysis.


### 2. Eye-Tracking Feature Extraction

The feature extraction pipeline includes:

| Feature category | Description |
|---|---|
| Blink features | Features describing eye-blinking behaviour |
| Fixation features | Features characterizing fixation behaviour, including fixation rate, duration, and spatial distribution. |
| Saccade features | Features describing rapid eye movements, including saccade amplitude, duration, and velocity. |
| Temporal gaze features | Features characterizing temporal and spatial properties of gaze behaviour. |

The extracted features are used as input to the machine learning and deep learning experiments.

### 3. Machine Learning Experiments

The `ml_experiments/` directory contains the implementation of  machine learning experiments.

The pipeline includes:

- Loading and preparing the extracted feature dataset.
- Participant-independent training and testing.
- Feature selection.
- Hyperparameter optimization using Optuna.
- Evaluation on held-out participants.
- Experiment tracking and model logging using MLflow.

The experiments investigate the performance of different machine learning models and feature-selection configurations.

### 4. Deep Learning Experiments

The `dl_experiments/` directory contains the implementation of deep learning models for cognitive load classification using eye-tracking sequences.


The deep learning pipeline includes:

- Loading and preparing the eye-tracking sequences.
- Creating PyTorch datasets and data loaders.
- Handling variable-length sequences.
- Training and validation.
- Evaluation using the selected checkpoint (with best validation F1-score for class 0) on held-out test participants.
- Generation of performance metrics and visualizations.


## Repository Structure

```text
├── configs/
│   └── configs.py
│
├── dl_experiments/
│   ├── models/
│   │   ├── build_model.py
│   │   ├── cnn_lstm.py
│   │   ├── gru.py
│   │   ├── inception_time.py
│   │   └── transformer.py
│   │
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── prepare_data.py
│   ├── run_experiment.py
│   ├── test.py
│   └── train.py
│
├── ml_experiments/
│   ├── results/
│   ├── build_experiment.py
│   ├── prepare_data.py
│   └── run_experiment.py
│
├── src/
│   ├── features/
│   │   ├── blink_features.py
│   │   ├── extract_features_pipline.py
│   │   ├── fixation_features.py
│   │   ├── saccade_features.py
│   │   └── temporal_gaze_features.py
│   │
│   ├── preprocessing/
│   │   ├── check_level_dublicate.py
│   │   ├── dataset_summary.py
│   │   ├── interpolation.py
│   │   ├── pass_filter.py
│   │   ├── quality_reporting.py
│   │   └── trial_filtering.py
│   │
│   └── utils/
│       └── utils.py
├── task_eyes_analysis.ipynb
├── user_analysis.ipynb
├── LICENSE
├── README.md
└── pyproject.toml

```


## Getting Started

### Prerequisites

- Python 3.10 or 3.11
- [uv](https://docs.astral.sh/uv/) — Python package and project manager
- Git

### 1. Clone the repository

```bash
git clone [YOUR_REPOSITORY_URL](https://github.com/TugaAhmed/vr-cognitive-load-eye-tracking.git)
cd vr-cognitive-load-eye-tracking
```

### 2. Install uv

If `uv` is not already installed, follow the [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/).

For example, on Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On macOS and Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Create the virtual environment and install dependencies

The project dependencies and Python version requirements are defined in `pyproject.toml`.

Run:

```bash
uv sync
```

### 4. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Running the Pipeline







## Citation

The repository is currently associated with a manuscript in preparation. The full citation and publication details will be provided once the manuscript is published.

For questions about the repository or requests to use it, please contact the author at tugakariem@gmail.com.

Please also cite the dataset when using the publicly available recordings. The dataset citation and DOI will be added once the dataset publication record is finalized.

## License

This repository is distributed under the license specified in the `LICENSE` file. Please refer to that file for the applicable terms of use.

For dataset usage and redistribution, please refer to the license and terms specified on the Hugging Face dataset page.

## Acknowledgements

We acknowledge all participants who volunteered for this study and contributed to the development of the VR eye-tracking dataset.

