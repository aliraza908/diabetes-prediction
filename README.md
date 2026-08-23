# Diabetes Risk Prediction

A binary classifier that estimates the probability a patient has diabetes from eight
routine clinical measurements, wrapped in a Flask app with a JSON API.

Built on the Pima Indians Diabetes dataset (768 patients). The interesting part of this
project is not the model — a logistic regression wins — but the two decisions that
actually move the needle: **handling missing values that were encoded as zeros**, and
**choosing a decision threshold that fits the screening use case** instead of accepting
the default 0.5.

---

## Results

Model selection is by 5-fold cross-validated ROC-AUC on the training split. Accuracy is
deliberately not the selection metric: the classes are imbalanced 65/35, so predicting
"not diabetic" for everyone already scores 65%.

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** | **0.844 ± 0.016** |
| Random Forest | 0.833 ± 0.023 |
| K-Nearest Neighbours | 0.832 ± 0.030 |
| Gradient Boosting | 0.821 ± 0.015 |
| Decision Tree | 0.786 ± 0.027 |

Held-out test set (154 patients, never used for model or threshold selection):

| Metric | Value |
|---|---|
| ROC-AUC | **0.813** |
| Recall (sensitivity) | **0.778** |
| Precision | 0.592 |
| F1 | 0.672 |
| Accuracy | 0.734 |

```
                 Predicted
                 Neg   Pos
Actual  Neg      71    29
        Pos      12    42     <- 12 missed cases out of 54
```

The tree ensembles losing to a linear model is not a bug. With 768 rows and eight
weakly-correlated features, there is not enough data for them to earn their extra
capacity, and cross-validation says so.

Numbers regenerate into `reports/metrics.json` on every training run.

---

## The two decisions that mattered

### 1. Zeros that are really missing values

Five columns report a minimum of `0`, which is physiologically impossible for a living
patient:

| Column | Rows with 0 | Share |
|---|---|---|
| Insulin | 374 | 48.7% |
| SkinThickness | 227 | 29.6% |
| BloodPressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose | 5 | 0.7% |

These are unrecorded measurements, not measurements of zero. Nearly half the insulin
column is affected — leaving it as-is pulls the column mean down by about 76 units and
teaches the model a relationship that does not exist.

They are converted to `NaN` in `src/data.py`, then median-imputed **inside the model
pipeline** so the imputation statistic is learned from the training fold only. Doing it
before the split would leak test-set information into training.

`Pregnancies` is left alone — zero pregnancies is real data.

### 2. A threshold chosen for the actual use case

For a screening tool, a missed diabetic patient is far costlier than a false alarm that a
follow-up test rules out. So the threshold is not left at 0.5. Instead the training script
takes the strictest cut-off that still reaches **≥75% recall**, measured on out-of-fold
predictions over the training set — never on the test set.

That lands on 0.45 and buys +7.4 points of recall (0.704 → 0.778, i.e. 4 fewer missed
cases out of 54) for 1.2 points of precision. Both operating points are recorded in
`reports/metrics.json` so the trade-off is auditable.

---

## Project layout

```
├── app.py                 Flask app: HTML form + JSON API
├── src/
│   ├── config.py          Paths, feature metadata, hyperparameters
│   ├── data.py            Loading and the zero → NaN cleaning step
│   ├── train.py           Model comparison, threshold selection, persistence
│   └── predict.py         Validation + inference, shared by web and API
├── tests/
│   └── test_pipeline.py   15 tests: cleaning, validation, inference, HTTP
├── notebooks/
│   └── 01-exploratory-data-analysis.ipynb
├── data/
│   ├── diabetes.csv                      Pima, 768 rows — the modelling dataset
│   └── diabetes_prediction_dataset.csv   100k rows — EDA context only
├── models/                Trained pipeline (generated)
└── reports/metrics.json   Evaluation results (generated)
```

Exploration lives in the notebook; everything the deployed model depends on lives in
`src/`. The trained artefact is reproducible from the command line, not by re-running
notebook cells in the right order.

The 100k-row secondary dataset has a different schema and is **not** merged into training.
It is used in the notebook only to confirm the age and BMI trends seen in 768 Pima
patients also hold at population scale.

---

## Running it

```bash
git clone https://github.com/aliraza908/diabetes-prediction.git
cd diabetes-prediction

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train      # trains, evaluates, writes models/ and reports/
python app.py            # http://127.0.0.1:5000
pytest -q                # 15 tests
```

`python -m src.train` prints the leaderboard and classification report, and is the only
step needed to reproduce every number in this README.

### JSON API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"Pregnancies":6,"Glucose":148,"BloodPressure":72,"SkinThickness":35,
       "Insulin":130,"BMI":33.6,"DiabetesPedigreeFunction":0.627,"Age":50}'
```

```json
{
  "label": "Diabetic",
  "positive": true,
  "probability": 0.8255,
  "threshold": 0.45,
  "model": "Logistic Regression"
}
```

Returns `400` with a readable message for missing, non-numeric or out-of-range fields, and
`503` from `/health` if the model artefact is missing.

---

## Limitations

- **768 patients from one population.** The Pima cohort is female, aged 21+, of Pima
  Indian heritage. Performance on a general population is unverified and likely worse.
- **Precision is 0.59 at the chosen threshold.** Roughly 4 in 10 flagged patients are
  false positives — acceptable for triage that feeds into a confirmatory test, not for
  standalone diagnosis.
- **Insulin is ~49% imputed.** Median imputation on that scale is a real assumption, not a
  detail; a model without the insulin column is worth comparing against.
- **Not a medical device.** This is a portfolio project and must not be used for clinical
  decisions.

---

## Licence

MIT — see [LICENSE](LICENSE).
