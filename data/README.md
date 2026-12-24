# Data Description

## Source

This project obtained SMD (Server Machine Dataset) data from Kaggle for server anomaly-detection experiments. SMD includes metrics for multiple machines. We preprocessed the broader SMD data and selected only **machine `machine-1-1`** for this project. The repository contains the preprocessed/exported `machine-1-1` split and a filtered `mac-1-1` variant with named telemetry features. SMD was introduced for server-machine monitoring and is associated with the OmniAnomaly work.

The machine-1-1 files use anonymized `col_*` feature names for that selected machine's metrics. The filtered files contain a smaller set of named server metrics for the same machine and are the easier starting point for interpretation. The supplied files are not a combined dataset containing selected rows or metrics from multiple machines.

## Files

| File | Rows (excluding header) | Columns | Purpose |
| --- | ---: | ---: | --- |
| `machine-1-1_train.csv` | 28,479 | 39 | Project-preprocessed/exported training data for selected machine 1-1; 38 feature/value columns plus `timestamp`. |
| `machine-1-1_test.csv` | 28,479 | 40 | Project-preprocessed/exported test data for selected machine 1-1; 38 metric columns, `timestamp`, and `label`. |
| `mac-1-1_filtered-train.csv` | 28,479 | 12 | Filtered project-preprocessed training data for selected machine 1-1, with named features and `timestamp`. |
| `mac-1-1_filtered-test.csv` | 28,479 | 13 | Filtered project-preprocessed test data for selected machine 1-1, with named features, `timestamp`, and `label`. |

The raw data files have `timestamp`, `col_0` through `col_37`, and, for test data, `label`. The filtered files have the following named columns.

## Filtered telemetry fields

| Column | Description |
| --- | --- |
| `timestamp` | Observation/order index or timestamp in the supplied file. |
| `cpu_r` | CPU-related rate/resource measure. |
| `load_1` | Short-window system load measure. |
| `load_5` | Medium-window system load measure. |
| `mem_u` | Memory usage measure. |
| `disk_q` | Disk queue measure. |
| `disk_r` | Disk read measure. |
| `disk_w` | Disk write measure. |
| `disk_u` | Disk usage measure. |
| `eth1_fi` | Ethernet 1 incoming traffic measure. |
| `eth1_fo` | Ethernet 1 outgoing traffic measure. |
| `tcp_timeouts` | TCP timeout count/measure. |

The unit and exact physical meaning of these values are not documented in this repository. Treat the names as descriptive aliases and consult the Kaggle SMD source or the project's upstream/preprocessing documentation for a precise schema.

The filtered test file header includes 13 columns: `timestamp`, `cpu_r`, `load_1`, `load_5`, `mem_u`, `disk_q`, `disk_r`, `disk_w`, `disk_u`, `eth1_fi`, `eth1_fo`, `tcp_timeouts`, and `label`.

## Labels

Both test files include a `label` column:

- `0.0` / `0`: normal;
- `1.0` / `1`: anomaly.

In the supplied test files, the label counts are:

| Label | Count |
| --- | ---: |
| Normal (0) | 25,785 |
| Anomaly (1) | 2,694 |

Training files do not contain a `label` column in the supplied repository.

## Preprocessing and notebook use

The broader SMD data was preprocessed before this project selected machine 1-1. The exported `machine-1-1` CSV files and the filtered `mac-1-1` CSV files are therefore project datasets derived from that preprocessing and selection. The notebook loads these CSV files, performs/continues relevant feature preparation, creates time sequences for the LSTM experiment, and compares reconstructed or predicted values against test labels.

When running outside Colab, update notebook paths to this directory, for example:

```python
df_train = pd.read_csv("data/machine-1-1_train.csv")
df_test = pd.read_csv("data/machine-1-1_test.csv")
```

## Data considerations

- Verify the exact Kaggle source page and dataset license before redistribution.
- The supplied `machine-1-1` and `mac-1-1` files represent the selected machine, not the complete multi-machine SMD collection.
- Confirm that the supplied values and labels match the intended SMD entity/machine split.
- The repository does not provide an upstream dataset manifest or unit metadata for every anonymized file/column.
- Full reproducible scripts/configuration for all project preprocessing steps are not included in the repository.
- Results can depend on feature selection, sequence length, threshold, and how anomalies are grouped or temporally scored.
