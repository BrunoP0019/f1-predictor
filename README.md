# F1 Race Outcome Predictor

Predicts Formula 1 race finishing positions and podium probability using
historical qualifying results, rolling driver/team form, track-specific
history, and weather data. Includes an interactive dashboard for exploring
predictions against actual race results.

**[Live demo →](#)** *(add your deployed Streamlit Cloud / Hugging Face Spaces link here)*

![dashboard screenshot](docs/screenshot.png)
*(add a screenshot or GIF of the running app here once deployed)*

## Why this project

Most beginner ML projects stop at "trained a model, got 85% accuracy."
This one is built around the full pipeline: collecting and cleaning real,
messy sports data, engineering features that reflect actual domain
knowledge about how races unfold, comparing against an honest baseline,
and shipping something a user can actually interact with.

## Approach

**Problem framing:** Two prediction tasks on the same feature set --
finishing position (regression) and podium finish (binary classification).

**Baseline:** A model using qualifying position alone. This matters more
than it sounds -- in F1, qualifying position is already a strong predictor
of the finish, so the real test is how much the engineered features
improve on that baseline, not the raw accuracy number.

**Features:** Built from historical data only (no leakage from the race
being predicted) --
- Rolling driver form (avg. finish over last 5 races)
- Rolling team/constructor form
- Driver's historical qualifying-to-race position swing
- Driver's historical average finish at this specific track
- Driver reliability (rolling DNF rate)
- Weather (air/track temp, rainfall)
- Pit stop count

**Model:** Gradient boosting (scikit-learn), chosen over a neural network
because this is tabular data with a relatively small number of rows per
season -- gradient boosting on tabular features this size reliably
outperforms deep learning and is far easier to interpret via feature
importance.

**Evaluation:** Chronological train/test split (not random) -- a random
split would let the model "see" a driver's later-season form while
predicting an earlier race, which would badly overstate performance. This
is one of the more important and most commonly-missed details in any
time-series-flavored ML project.

**Error analysis:** *(fill in once you've run this -- see `notebooks/` for
exploration. Look specifically at wet-weather races and mid-season driver
swaps, both of which are likely failure modes for this feature set.)*

## Project structure

```
f1-predictor/
├── data/
│   ├── raw/              # Per-season CSVs pulled via FastF1
│   └── processed/        # Feature-engineered dataset used for training
├── notebooks/            # Exploratory analysis, error analysis
├── src/
│   ├── collect_data.py   # Pulls race weekend data from FastF1
│   ├── build_features.py # Engineers rolling form, track history, etc.
│   └── train_model.py    # Trains baseline + gradient boosting models
├── app/
│   └── app.py            # Streamlit dashboard
├── models/                # Saved trained models (.pkl)
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd f1-predictor
pip install -r requirements.txt
```

## Usage

Run these in order -- each step writes the file the next step reads.

**1. Collect raw data** (pulls multiple seasons via FastF1; first run is
slow since it's hitting the API, later runs are fast due to local caching):

```bash
python src/collect_data.py --start-year 2018 --end-year 2025
```

**2. Build engineered features:**

```bash
python src/build_features.py
```

**3. Train models:**

```bash
python src/train_model.py
```

This prints baseline vs. full-model performance and feature importances
to the console -- worth saving this output somewhere for your README/resume
talking points.

**4. Run the dashboard:**

```bash
streamlit run app/app.py
```

## Results

*(Fill this in after running `train_model.py` -- e.g.)*

| Model | MAE (positions) | Improvement over baseline |
|---|---|---|
| Baseline (quali position only) | X.XX | -- |
| Full model (gradient boosting) | X.XX | XX% |

| Model | Podium Accuracy | Precision | Recall |
|---|---|---|---|
| Baseline | X.XX | -- | -- |
| Full model | X.XX | X.XX | X.XX |

## What I'd improve with more time

*(This section is genuinely worth keeping in the final README -- it shows
self-awareness and direction, which interviewers consistently respond well
to. Some honest candidates: incorporating practice/FP session pace, modeling
DNFs as a separate stage rather than folding into the finish-position
regression, race-specific feature importance via SHAP rather than only
global importance, live upcoming-race prediction instead of historical-only.)*

## Data source

Built on [FastF1](https://github.com/theOehrly/Fast-F1), an open-source
Python library providing access to official F1 timing data, results, and
telemetry.
