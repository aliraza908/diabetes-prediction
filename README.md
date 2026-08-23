# Diabetes Risk Prediction

A binary classifier that estimates the probability a patient has diabetes from eight
routine clinical measurements, wrapped in a Flask app with a JSON API.

Built on the Pima Indians Diabetes dataset (768 patients). **This is a methodology
project**: the effort went into evaluation rather than architecture, because on this data
the model choice turns out not to matter much.

That last claim is measured, not assumed. Five model families — linear, instance-based,
tree, and boosted — were compared under identical cross-validation, and the four
strongest land within **0.024 ROC-AUC of each other** (0.821 to 0.844). When
swapping a logistic regression for a 400-tree random forest moves the metric by less than
its own fold-to-fold standard deviation, the binding constraint is the data, not the
model. So the work went into the things that *do* change the answer:

- **Missing values encoded as zeros** — up to 49% of one column. Converting them to NaN
  and imputing inside the pipeline, so the imputation statistic never sees the test fold.
- **ROC-AUC rather than accuracy** for model selection, on classes imbalanced 65/35.
- **A decision threshold chosen for the use case** instead of left at the library
  default of 0.5, and tuned on out-of-fold predictions rather than the test set.
- **Repeated cross-validation rather than a single split**, because accuracy on 154 rows
  swings 13.8 points depending on which rows land in it.

The logistic regression wins. That is the honest result on 768 rows.

---

## Results

Headline numbers come from **repeated cross-validation over the whole dataset** — 5 folds
× 10 repeats, 50 fits. A single held-out split of 154 patients is too noisy to quote on
its own, and the spread below is the evidence for that claim:

| Metric | Mean | SD | Range across 50 fits |
|---|---|---|---|
| **ROC-AUC** | **0.837** | 0.032 | 0.757 – 0.916 |
| Accuracy | 0.758 | 0.031 | 0.693 – 0.831 |
| Recall | 0.720 | 0.065 | 0.547 – 0.852 |
| Precision | 0.637 | 0.045 | 0.552 – 0.755 |
| F1 | 0.674 | 0.042 | 0.552 – 0.772 |

**Accuracy moves 13.8 points between the luckiest and unluckiest of these 50 splits.**
A single accuracy figure from one split of this dataset is therefore substantially a
report of which rows it happened to test on. That is why ROC-AUC leads here, and why the
spread is published alongside the mean.

### Model selection

By 5-fold cross-validated ROC-AUC on the training split. Accuracy is deliberately not the
selection metric: predicting "not diabetic" for everyone already scores 65%.

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** | **0.844 ± 0.016** |
| Random Forest | 0.833 ± 0.023 |
| K-Nearest Neighbours | 0.832 ± 0.030 |
| Gradient Boosting | 0.821 ± 0.015 |
| Decision Tree | 0.786 ± 0.027 |

The tree ensembles losing to a linear model is not a bug. With 768 rows and eight
weakly-correlated features there is not enough data for them to earn their extra
capacity, and cross-validation says so.

### Held-out split (secondary check)

154 patients, never used for model or threshold selection:

| Metric | Value |
|---|---|
| ROC-AUC | 0.813 |
| Recall (sensitivity) | 0.778 |
| Precision | 0.592 |
| F1 | 0.672 |
| Accuracy | 0.734 |

```
                 Predicted
                 Neg   Pos
Actual  Neg      71    29
        Pos      12    42     <- 12 missed cases out of 54
```

This split landed slightly below the 0.758 resampled mean — well within one standard
deviation, and exactly the kind of variation the table above predicts. It is kept as a
sanity check that the pipeline generalises to data it has never touched, not as the
headline.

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
- **Model choice appears to be the wrong lever here.** Four of the five families tried
  land within 0.024 ROC-AUC of each other, which suggests further gains would need more
  patients or better features rather than a better classifier. That is an inference from
  this comparison only — it is not a claim about the best result achievable on this
  dataset, which I have not attempted to establish.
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
