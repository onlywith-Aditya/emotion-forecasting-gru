# 😊 Daily Emotion Forecasting with GRU

A lightweight Gated Recurrent Unit (GRU) model that forecasts **next-day emotional
affect** from the previous 7 days of mood, with a Streamlit demo.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.15-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.29-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> Research project — Dept. of Computer Applications, Manipal University Jaipur
> Paper: *Emotion Prediction Model: Using GRU Forecasting* (2025)

---

## Table of contents

- [Overview](#overview)
- [Key features](#key-features)
- [Project structure](#project-structure)
- [Quickstart](#quickstart)
- [Data format](#data-format)
- [Training](#training)
- [Evaluation & baselines](#evaluation--baselines)
- [Running the app](#running-the-app)
- [Reproducibility](#reproducibility)
- [Results](#results)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

Daily mood is a noisy, low-signal time series. This project reproduces the paper's
pipeline end to end:

1. **Data** — Matero & Schwartz *Affective Language Forecasting* daily scores
   (`user_id`, `day_id`, `affect`, `intensity`).
2. **Preprocessing** — per-user 7-day sliding windows, MinMax normalisation
   (fit on **train only**), oversampling of extreme targets.
3. **Model** — 2-layer GRU (64 → 32 units) + BatchNorm + Dropout + Dense head,
   sigmoid output, ~24k trainable parameters.
4. **Loss** — Weighted MAE (extreme high / low affect up-weighted).
5. **Evaluation** — MAE, RMSE, R² against mean and persistence baselines.
6. **App** — Streamlit demo combining the GRU forecast with interpretable trend rules.

---

## Key features

- ✅ **Reproducible** — fixed seeds, pinned requirements, deterministic ops
- ✅ **No data leakage** — scalers fit on the training split only
- ✅ **Group-aware split** — users never appear in both train and test
- ✅ **Honest baselines** — mean predictor and persistence model included
- ✅ **Single-command training / evaluation / app**
- ✅ **Unit tests** for the data pipeline, model and loss

---

## Project structure

```text
emotion-forecasting-gru/
├── app/
│   └── streamlit_app.py   # interactive demo
├── configs/
│   ├── default.yaml       # paper pipeline, user-grouped split
│   └── synthetic.yaml     # reproduces the originally reported MAE (see below)
├── data/                  # put the raw CSV here (gitignored)
├── docs/images/           # figures used in this README
├── results/               # model, scalers, metrics (generated, gitignored)
├── scripts/
│   ├── train.sh
│   └── evaluate.sh
├── src/
│   ├── config.py          # YAML loading + seed fixing
│   ├── data.py            # loading, splitting, windowing, scalers
│   ├── losses.py          # WeightedMAE
│   ├── model.py           # GRU architecture
│   ├── train.py           # training CLI
│   ├── evaluate.py        # baselines + metrics CLI
│   └── predict.py         # single-sequence inference
├── tests/                 # pytest unit tests
├── requirements.txt
└── pytest.ini
```

---

## Quickstart

> **Python 3.10 or 3.11 is required.** TensorFlow 2.15 does not support Python 3.12+.

```bash
git clone https://github.com/onlywith-Aditya/emotion-forecasting-gru.git
cd emotion-forecasting-gru

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Then download the dataset (see [Data format](#data-format)) and:

```bash
python -m src.train                    # train → results/
python -m src.evaluate                 # metrics + baselines
streamlit run app/streamlit_app.py     # demo
pytest                                 # run tests
```

---

## Data format

The dataset is not included. Place `daily_all_labels.csv` from the
*Affective Language Forecasting* release in `data/raw/`. See
[`data/README.md`](data/README.md) for the source and column details.

| Column      | Description                |
|-------------|----------------------------|
| `user_id`   | anonymised user identifier |
| `day_id`    | day index                  |
| `affect`    | daily affect score         |
| `intensity` | daily intensity score      |

---

## Training

```bash
python -m src.train --config configs/default.yaml
# or
bash scripts/train.sh configs/default.yaml
```

Hyperparameters live in [`configs/default.yaml`](configs/default.yaml):

| Setting              | Value                          |
|----------------------|--------------------------------|
| Window size          | 7 days                         |
| GRU units            | 64 → 32                        |
| Dropout              | 0.2                            |
| Optimizer            | Adam, lr 1e-3, clipnorm 1.0    |
| Batch size / epochs  | 32 / up to 80                  |
| Early stopping       | patience 15 (val loss)         |
| LR schedule          | ReduceLROnPlateau ×0.5, pat. 8 |
| Loss                 | Weighted MAE (low ×2, high ×3) |

Outputs written to `results/`: `model.keras`, `scaler.joblib`, `metrics.json`,
`history.json`.

---

## Evaluation & baselines

```bash
python -m src.evaluate --config configs/default.yaml
```

Reports MAE, RMSE and R² on the held-out test users for:

- **GRU** — the trained model
- **Mean** — always predicts the training-set mean
- **Persistence** — predicts that tomorrow equals today

Results are saved to `results/baselines.json`. Any useful model must beat the
persistence baseline, which is strong on daily mood data.

---

## Running the app

```bash
streamlit run app/streamlit_app.py
```

Pick a mood for each of the last 7 days and the app forecasts day 8. Clear patterns
(all days identical, a strong upward or downward trend, high volatility) are handled
by transparent rules; everything else goes to the GRU. The app always shows which
path produced the forecast.

---

## Reproducibility

Two configurations are provided:

| Config           | Split          | Synthetic sequences | Purpose                         |
|------------------|----------------|---------------------|---------------------------------|
| `default.yaml`   | by user        | no                  | honest held-out evaluation      |
| `synthetic.yaml` | random windows | yes (600)           | reproduces the reported MAE     |

The paper reports **MAE = 0.0243**. That figure came from the reference
implementation, which appended 600 constant 7-day sequences (one mood repeated,
target equal to that mood) to the data before a random split. Those sequences are
trivially predictable and some land in the test set, so they pull the error down.
`synthetic.yaml` reproduces that setup; `default.yaml` is the setting to use when
judging real forecasting ability.

---

## Results

Figures from the original experiment notebook (random split, raw affect scale):

| Metric | Value  |
|--------|--------|
| MAE    | 0.1708 |
| RMSE   | 0.3400 |
| R²     | 0.4428 |

<p align="center">
  <img src="docs/images/training_curves.png" alt="Training and validation loss curves" width="48%">
  <img src="docs/images/actual_vs_predicted.png" alt="Actual vs predicted affect" width="48%">
</p>

Run `python -m src.evaluate` to produce metrics for the refactored pipeline
(user-grouped split, normalised scale) with baselines.

---

## Limitations

- Daily affect is noisy; next-day forecasts from 7 days of history have a low ceiling.
- Only two features (affect, intensity) are used — no text, sleep or context signals.
- The demo's mood labels are mapped to fixed scores, a simplification of the
  continuous affect scale.
- Not a clinical tool and should not be used for diagnosis.

---

## Citation

```bibtex
@misc{dadhich2025emotiongru,
  title  = {Emotion Prediction Model: Using GRU Forecasting},
  author = {Dadhich, Aditya},
  year   = {2025},
  note   = {Manipal University Jaipur}
}
```

---

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

- Matero & Schwartz for the *Affective Language Forecasting* dataset.
- Dept. of Computer Applications, Manipal University Jaipur.
