# Diabetes Risk Prediction

A machine learning system that estimates the probability a patient has diabetes from eight
routine clinical measurements, served through a Flask web app with a JSON API.

**ROC-AUC 0.837** (± 0.032 across 50 cross-validated fits) with **77.8% sensitivity** at
the deployed operating point. Fully reproducible: one command retrains the model and
regenerates every number in this README.

```bash
pip install -r requirements.txt
python -m src.train      # trains, evaluates, writes models/ and reports/
python app.py            # http://127.0.0.1:5000
```

---

## Results

Headline metrics come from repeated stratified cross-validation — 5 folds × 10 repeats,
50 fits — rather than a single split, so the reported spread reflects genuine model
stability.

| Metric | Mean | SD | Range across 50 fits |
|---|---|---|---|
| **ROC-AUC** | **0.837** | 0.032 | 0.757 – 0.916 |
| Accuracy | 0.758 | 0.031 | 0.693 – 0.831 |
| Recall | 0.720 | 0.065 | 0.547 – 0.852 |
| Precision | 0.637 | 0.045 | 0.552 – 0.755 |
| F1 | 0.674 | 0.042 | 0.552 – 0.772 |

### Model selection

Five model families compared under identical cross-validation, ranked by ROC-AUC. With
classes imbalanced 65/35, accuracy is a poor selection metric — predicting "not diabetic"
for everyone scores 65%.

| Model | CV ROC-AUC |
|---|---|
| **Logistic Regression** | **0.844 ± 0.016** |
| Random Forest | 0.833 ± 0.023 |
| K-Nearest Neighbours | 0.832 ± 0.030 |
| Gradient Boosting | 0.821 ± 0.015 |
| Decision Tree | 0.786 ± 0.027 |

The four strongest land within 0.024 ROC-AUC of each other — less than the fold-to-fold
standard deviation. On 768 rows with eight weakly-correlated features, the data is the
binding constraint rather than model capacity, and the simplest model wins.

### Held-out evaluation

154 patients, never used for model or threshold selection:

| Metric | Value |
|---|---|
| ROC-AUC | 0.813 |
| Recall | 0.778 |
| Precision | 0.592 |
| Accuracy | 0.734 |

```
                 Predicted
                 Neg   Pos
Actual  Neg      71    29
        Pos      12    42
```

---

## Engineering highlights

### Missing data recovery

Five columns record `0` where a measurement is physiologically impossible — a living
patient cannot have a BMI or blood glucose of zero. These are unrecorded measurements
encoded as zeros:

| Column | Rows with 0 | Share |
|---|---|---|
| Insulin | 374 | 48.7% |
| SkinThickness | 227 | 29.6% |
| BloodPressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose | 5 | 0.7% |

Nearly half the insulin column is affected; treating those zeros as real values pulls the
column mean down by about 76 units. They are converted to `NaN` and median-imputed
**inside the model pipeline**, so the imputation statistic is learned from the training
fold only — imputing before the split would leak test data into training. `Pregnancies` is
left untouched, since zero pregnancies is real data.

### Threshold selection for the use case

The default 0.5 cut-off is a library convention, not a clinical decision. For screening, a
missed case costs more than a false alarm that a follow-up test resolves, so the training
script selects the strictest threshold still reaching **≥75% recall**, measured on
out-of-fold predictions over the training set.

That lands on 0.45 and buys 7.4 points of recall (0.704 → 0.778 — four fewer missed cases
out of 54) for 1.2 points of precision. Both operating points are recorded in
`reports/metrics.json` so the trade-off is auditable.

### Leakage discipline

Imputation and scaling are pipeline steps, not preprocessing. Every cross-validation fold
refits them from scratch on its own training data. The decision threshold is tuned on
out-of-fold predictions, never on the held-out set.

---

## Project layout

```
├── app.py                 Flask app: HTML form + JSON API
├── src/
│   ├── config.py          Paths, feature metadata, hyperparameters
│   ├── data.py            Loading and missing-value recovery
│   ├── train.py           Model comparison, threshold selection, persistence
│   └── predict.py         Validation + inference, shared by web and API
├── tests/
│   └── test_pipeline.py   15 tests: cleaning, validation, inference, HTTP
├── notebooks/
│   └── 01-exploratory-data-analysis.ipynb
├── data/
│   ├── diabetes.csv                      Pima, 768 rows — modelling dataset
│   └── diabetes_prediction_dataset.csv   100k rows — EDA context
├── models/                Trained pipeline (generated)
└── reports/metrics.json   Evaluation results (generated)
```

Exploration lives in the notebook; everything the deployed model depends on lives in
`src/`. The trained artefact is reproducible from the command line rather than by
re-running notebook cells in order.

The 100k-row secondary dataset has a different schema and is not merged into training. The
notebook uses it to confirm the age and BMI trends seen in the Pima cohort also hold at
population scale.

---

## Usage

```bash
git clone https://github.com/aliraza908/diabetes-prediction.git
cd diabetes-prediction

python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train      # reproduces every number above
python app.py            # http://127.0.0.1:5000
pytest -q                # 15 tests
```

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

Returns `400` with a readable message for missing, non-numeric or out-of-range fields.
`GET /health` reports service and model status.

---

## Limitations

- **Cohort scope.** The Pima dataset is 768 female patients aged 21+ of Pima Indian
  heritage. Performance on a broader population is unverified.
- **Precision at the chosen threshold is 0.59.** Suited to triage feeding a confirmatory
  test, not standalone diagnosis.
- **Insulin is ~49% imputed.** Median imputation at that scale is a modelling assumption
  worth testing against a variant that drops the column.
- **Model choice is not the lever here.** The four strongest families sit within 0.024
  ROC-AUC; further gains likely need more patients or better features. This is an
  inference from the comparison run here, not a claim about the best achievable result.
- Not a medical device. Built as a portfolio project.

---

## Licence

MIT — see [LICENSE](LICENSE).
