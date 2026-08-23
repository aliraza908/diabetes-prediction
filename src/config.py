"""Paths, feature definitions and hyperparameters shared across the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

PIMA_CSV = DATA_DIR / "diabetes.csv"
MODEL_PATH = MODEL_DIR / "diabetes_pipeline.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"

TARGET = "Outcome"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Columns where a recorded 0 is physiologically impossible and therefore encodes
# a missing measurement rather than a real value. Pregnancies and the derived
# pedigree score are legitimately allowed to be 0.
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Human-readable metadata used by the web form and by input validation.
FEATURE_META = {
    "Pregnancies": ("Pregnancies", "count", 0, 20),
    "Glucose": ("Glucose", "mg/dL", 0, 300),
    "BloodPressure": ("Blood pressure", "mm Hg", 0, 200),
    "SkinThickness": ("Skin thickness", "mm", 0, 100),
    "Insulin": ("Insulin", "mu U/ml", 0, 900),
    "BMI": ("BMI", "kg/m²", 0.0, 70.0),
    "DiabetesPedigreeFunction": ("Diabetes pedigree function", "score", 0.0, 3.0),
    "Age": ("Age", "years", 1, 120),
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# A single 154-row test split is noisy: accuracy on this dataset swings by more than
# 10 points depending on which rows land in it. The headline numbers therefore come
# from repeated cross-validation over the whole dataset (5 folds x 10 repeats = 50
# fits), with the single held-out split kept only as a secondary check.
CV_REPEATS = 10

# Minimum sensitivity the deployed model must reach. This is a screening tool:
# a missed diabetic patient costs far more than a false alarm that gets ruled out
# by a follow-up test, so recall is constrained and precision is what we optimise
# within that constraint.
RECALL_TARGET = 0.75
