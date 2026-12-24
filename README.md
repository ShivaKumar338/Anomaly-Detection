# Anomaly Detection with the Server Machine Dataset

## Overview

This project studies anomaly detection on server-machine telemetry from the **Server Machine Dataset (SMD)** available on Kaggle. The source SMD collection contains metrics from many machines; we preprocessed the data and selected **one machine, `machine-1-1`**, for this project. The repository includes the exported/preprocessed `machine-1-1` train/test data, a filtered/feature-selected `mac-1-1` variant, and Jupyter notebook experiments for identifying unusual observations in time-series telemetry.

The main workflow is in `Anomaly_Detection_model_training.ipynb`. It explores both reconstruction-based and sequence-based approaches, including:

- a dense autoencoder;
- an LSTM-based sequence autoencoder;
- reconstruction-error/MSE analysis for anomaly scoring;
- threshold selection and comparison of anomaly predictions; and
- evaluation plots and confusion matrices.

The trained LSTM autoencoder artifact is stored as `lstm_autoencoder_model.keras`.

## Repository contents

| Path | Description |
| --- | --- |
| `Anomaly_Detection_model_training.ipynb` | Data loading, preparation, model training/evaluation, anomaly-threshold analysis, and model export experiments. |
| `lstm_autoencoder_model.keras` | Saved Keras LSTM autoencoder model. |
| `data/` | SMD training/test CSV files and dataset documentation. |
| `data/README.md` | Detailed description of the supplied data files and columns. |

## Data

The project uses SMD server telemetry obtained from Kaggle. After preprocessing the broader SMD data, we selected one machine (`machine-1-1`) rather than combining metrics from the other machines. The repository provides:

- preprocessed/exported SMD `machine-1-1` train/test files with anonymized `col_*` metrics;
- filtered `mac-1-1` train/test files with a smaller set of named telemetry features; and
- test labels used to evaluate detected anomalies.

See [`data/README.md`](data/README.md) for file names, shapes, columns, and label information.

The supplied CSV files contain 28,479 data rows each (not counting the header). The test sets contain 2,694 observations labeled as anomalies and 25,785 labeled as normal in the supplied files.

## Notebook workflow

The notebook is organized to:

1. load and inspect the SMD train/test CSV files;
2. select the model features and prepare sequences;
3. train dense and LSTM autoencoder variants;
4. reconstruct normal behavior and calculate reconstruction error;
5. select or compare anomaly thresholds;
6. evaluate predictions with labels and plots; and
7. save the LSTM autoencoder.

Exact preprocessing, feature selection, sequence length, and threshold choices should be taken from the notebook because some experiments use intermediate derived datasets.

## Running

The notebook was developed for Jupyter/Google Colab and expects a Python environment with packages such as:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `tensorflow` / Keras

Some notebook cells use Google Colab paths such as `/content/machine-1-1_train.csv`. When running locally, update those paths to the repository's `data/` directory, for example:

```python
df_train = pd.read_csv("data/machine-1-1_train.csv")
df_test = pd.read_csv("data/machine-1-1_test.csv")
```

Open `Anomaly_Detection_model_training.ipynb` in Jupyter or Colab, select a compatible Python environment, install the required packages, and run the cells in order.

## Prediction website

A FastAPI prediction workbench is included for developers and operators:

```bash
python app.py
```

Alternatively, run `uvicorn app:app --reload`. Then open `http://localhost:5000` (or the Uvicorn port). The interface supports:

- CSV upload for multiple sequences;
- pasted 40-row × 11-feature input;
- loading a 40-row sample from `data/mac-1-1_filtered-test.csv`;
- configurable MSE threshold; and
- model-backed normal/anomaly results.

The saved model's input contract is 40 timesteps × 11 features:

`cpu_r`, `load_1`, `load_5`, `mem_u`, `disk_q`, `disk_r`, `disk_w`, `disk_u`, `eth1_fi`, `eth1_fo`, `tcp_timeouts`

The model reconstructs 440 values. The backend calculates mean squared reconstruction error and compares it with the threshold. The notebook documents `0.000350` as an example/analyzed threshold; it can be changed from the workbench.

API routes for full-stack or agent integration:

- `GET /api/schema` — input features and model contract;
- `GET /api/sample` — 40-row sample sequence;
- `POST /api/predict` — JSON body containing `sequence` and optional `threshold`;
- `POST /api/predict-upload` — multipart CSV upload with `file`, optional `step`, and optional `threshold`.

Example JSON request:

```json
{
  "sequence": [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]],
  "threshold": 0.000350
}
```

The example sequence above is illustrative only and must contain 40 rows, each with 11 numeric feature values. The frontend and API do not accept a 1-row sequence.

The backend requires TensorFlow/Keras and FastAPI:

```bash
pip install fastapi uvicorn python-multipart tensorflow pandas numpy
```

## Results and interpretation

Autoencoders are trained to reconstruct normal or predominantly normal operating patterns. Samples with larger reconstruction error are considered more anomalous. Threshold choice can strongly affect precision and recall, so the notebook's threshold and confusion-matrix experiments should be used when interpreting results rather than assuming that a fixed error cutoff is optimal for every machine or operating condition.

## Notes

- A Kaggle dataset/collection identifier or source URL was not included in the repository, so this README describes the source as SMD data obtained from Kaggle without inventing a specific dataset page or license.
- The repository data is a one-machine selection from the broader SMD collection after project preprocessing; it should not be interpreted as combined telemetry from all SMD machines.
- The notebook contains multiple experiments and may require path adjustments when moved from Colab to a local environment.
- Confirm dataset licensing and redistribution terms before publishing or redistributing the source data.
