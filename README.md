# THz_Vortex_ANN

## THz vortex field recognition for ranging and spin-dependent information transmission

[中文使用说明](README.zh-CN.md)

This repository contains the image classification workflow associated with the manuscript

> **Programmable Terahertz Vortex Interference Metachip for Femtosecond-Scale Nanometer-Level Ranging and High-Density Spin-Dependent Information Transmission**

The main example identifies which of 25 selected spatial encodings produced a THz vortex field image (Fig. 5e–f). Each output represents one known encoding. The classifier does not decode arbitrary 32-bit patterns. A second configuration supports distance-bin classification (Fig. 5b–d).

**Code only.** Supply local images and labels. The repository contains no dataset, trained weights or experimental results.

## Quick Start

Run the commands from the repository root in a Python environment with the [dependencies](#dependencies) installed.

1. Prepare simulated images and a label CSV as described under [Local inputs](#local-inputs).
2. Train the 25-class classifier and save its model. Alternatively, run [THz_25Class.ipynb](THz_25Class.ipynb) with the same input paths.

```bash
python thz_classifier_save_model.py --images data/simulated/figure/source --labels data/simulated/chuli11.csv --out runs/encoding25
```

3. Evaluate independent measured fields using the saved model and class order.

```bash
python evaluate.py --run runs/encoding25 --images data/measured/figure/source --labels data/measured/chuli11.csv --out runs/encoding25/measured
```

4. To classify unlabeled images, omit `--labels`.

```bash
python evaluate.py --run runs/encoding25 --images data/unknown --out runs/encoding25/unknown
```

Choose a new output directory for each run. Use `--help` with either script to see all options.

## Structure

### 1. [thz_classifier_save_model.py](thz_classifier_save_model.py)

Trains a fully connected artificial neural network (ANN). Each input map contributes 784 features. The last layer returns one softmax probability per class.

| Profile | Hidden units (ReLU) | Outputs | Basis |
| --- | --- | ---: | --- |
| `encoding` (default) | 6000 → 2500 → 250 | 25 | The 25-class training notebook |
| `ranging` | 500 | 80 | Architecture described for Fig. 5b |

The encoding defaults follow the notebook. Training uses Adam at 0.005, categorical cross-entropy, one-hot labels, batches of 50 and 50 epochs. The code adds a configurable seed (default 42) to the original unstratified random split. The default holdout fraction is 0.33. For 2,500 images this yields 1,675 training and 825 holdout images. Use `--test-size 0` to fit all simulated images, or `--num-classes N` for a different number of classes. Every class must appear in the training subset.

### 2. [thz_data.py](thz_data.py)

Reads numerically named images, converts them to grayscale, resizes each to 28 × 28 using bicubic interpolation, flattens it and scales the values to [0, 1]. Class labels are read as text to preserve leading zeros. Decimal identifiers are sorted numerically and other label sets alphabetically. The saved class order is reused for evaluation.

### 3. [evaluate.py](evaluate.py)

Reloads the model without retraining. Labeled evaluation produces accuracy, cross-entropy, per-image predictions and a confusion matrix. Rows indicate true classes and columns indicate predictions. The plot shows fractions within each true class. Gray rows have no observations. For long label strings, the axes use zero-based indices into `classes` in `config.json`.

### 4. [THz_25Class.ipynb](THz_25Class.ipynb)

Interactive version of the encoding workflow. Edit the paths in the first code cell, run the training cells, then inspect the curves and holdout matrix. Set `VALIDATE_MEASURED = True` to evaluate a separate experimental set. Clear outputs before sharing the notebook.

### 5. Local run files

| Generated path under the training directory | Contents |
| --- | --- |
| `model.keras`, `config.json` | Final model, class order, input dimensions and settings. Keep the pair together. |
| `split.csv`, `history.csv` | Image assignments and training metrics per epoch |
| `holdout/` | Simulation holdout results, if enabled |
| `measured/` | Independent evaluation with the example command above |

Labeled results include `predictions.csv`, `metrics.json`, `confusion_counts.csv` and `confusion_matrix.png`. Prediction without labels writes only `predictions.csv`. Confidence denotes the maximum softmax score.

## Local inputs

The following paths illustrate the expected layout on your machine. They can be changed in the commands.

```text
data/
├── simulated/
│   ├── chuli11.csv
│   └── figure/source/    1.jpg, 2.jpg, …, 10.jpg, …
└── measured/
    ├── chuli11.csv
    └── figure/source/    1.jpg, 2.jpg, …
```

- Use one image per sample per folder, with a unique numeric stem and JPG, JPEG or PNG extension. Match the image scale, orientation and field rendering across splits.
- Use a UTF-8 CSV with one row per sample. The original single-column header is `SPECIES`. Row order must follow numeric image order. The loader cannot detect a shuffled single-column CSV.
- For explicit pairing, use headers `filename,SPECIES`. Include the first folder's exact basename and extension once per row. Use `--column` for a different label header.
- Keep the same ID-to-encoding mapping across datasets. The notebook uses IDs 0–24. The mapping to the individual 32-bit sequences must come from your own experiment.
- Train only on simulations. Keep measured images separate. An image-level random split can put related acquisitions on both sides. For grouped evaluation, prepare disjoint folders by acquisition, train with `--test-size 0` and evaluate the other folder separately.

## Ranging configuration

For phase-only input, provide one folder. To use aligned intensity and phase maps, pass both folders in a fixed order with identical numeric image IDs. The example assumes 80 distinct distance labels in a CSV column named `distance`.

```bash
python thz_classifier_save_model.py --profile ranging --images data/range_sim/intensity data/range_sim/phase --labels data/range_sim/labels.csv --column distance --out runs/ranging80
python evaluate.py --run runs/ranging80 --images data/range_exp/intensity data/range_exp/phase --labels data/range_exp/labels.csv --out runs/ranging80/measured
```

The manuscript gives the hidden and output widths. Concatenating aligned flattened images and reusing the encoding optimizer settings are implementation choices for this example. The original ranging training script was unavailable. The loader verifies the channel count and image IDs. Keep the channel order consistent manually. Predictions are discrete labels. Physical distances and precision require the experimental bin calibration.

## Dependencies

Use a separate environment, for example with Python 3.13. Install [requirements.txt](requirements.txt) before training.

```bash
python -m pip install -r requirements.txt
```

| Dependency | Purpose |
| --- | --- |
| TensorFlow, Keras | ANN training, saving and inference |
| NumPy, pandas | Feature arrays, labels and output tables |
| Pillow | Image conversion and resizing |
| scikit-learn | Train/test split and classification metrics |
| Matplotlib | Training curves and confusion matrices |

Optional notebook interface in the same environment

```bash
python -m pip install jupyterlab
python -m jupyterlab THz_25Class.ipynb
```

A one-epoch smoke test with synthetic inputs used Python 3.13.5, TensorFlow 2.20.0rc0, Keras 3.11.0, NumPy 2.3.1, pandas 2.3.1, Pillow 11.1.0, scikit-learn 1.7.1 and Matplotlib 3.10.0. Library versions and hardware can affect training results.

## Interpretation

The manuscript reports **93.4%** accuracy on measured THz fields for the 25-encoding experiment. Training accuracy and simulation holdout accuracy answer different questions. This code computes each metric from local inputs. A comparison with the manuscript requires the original experimental data, label mapping and training conditions.

## Citation

Huijun Zhao, Jiaxing Guo, Fei Fan, Yunyun Ji, Hao Wang, Ruotao Yu, Shiqiang Zhao, Yang Zhang, Jierong Cheng, Shengjiang Chang and Wentao Xu. *Programmable Terahertz Vortex Interference Metachip for Femtosecond-Scale Nanometer-Level Ranging and High-Density Spin-Dependent Information Transmission*. Manuscript.

## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 Jiaxing Guo
