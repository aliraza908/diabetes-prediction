"""Train and compare candidate models, then persist the best one.

Run with:  python -m src.train

Every candidate is a full ``Pipeline`` (impute -> scale -> classify) so that the
imputer and scaler are fitted inside each cross-validation fold. Models are ranked
by cross-validated ROC-AUC rather than accuracy: with a 65/35 class split, a model
that predicts "not diabetic" for everyone already scores 65% accuracy.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CV_FOLDS,
    CV_REPEATS,
    FEATURES,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    RANDOM_STATE,
    RECALL_TARGET,
    REPORT_DIR,
)
from .data import load_splits


def build_pipeline(estimator) -> Pipeline:
    """Wrap an estimator in the shared preprocessing steps."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", estimator),
        ]
    )


def candidate_models() -> dict:
    """The model zoo that gets compared on every run.

    ``class_weight="balanced"`` is used where available so the minority (diabetic)
    class is not drowned out by the majority class.
    """
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            )
        ),
        "K-Nearest Neighbours": build_pipeline(KNeighborsClassifier(n_neighbors=15)),
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(
                max_depth=4, class_weight="balanced", random_state=RANDOM_STATE
            )
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(
                n_estimators=400,
                max_depth=8,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "Gradient Boosting": build_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
    }


def best_threshold(pipeline, X_train, y_train, cv, recall_target=RECALL_TARGET) -> float:
    """Pick the strictest cut-off that still reaches the required sensitivity.

    The default 0.5 cut-off is an artefact of how ``predict`` is implemented, not a
    clinical decision. Here the operating point is chosen deliberately: keep only
    thresholds whose recall clears ``recall_target``, then take the highest such
    threshold, which is the one that raises that recall with the fewest false alarms.

    The search runs on *out-of-fold* predictions over the training set, so the
    held-out test set is never used to pick the threshold and the reported test
    scores stay honest.
    """
    oof_proba = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    grid = np.linspace(0.15, 0.85, 141)
    passing = [
        t for t in grid if recall_score(y_train, (oof_proba >= t).astype(int)) >= recall_target
    ]
    if not passing:
        # No cut-off reaches the target; fall back to the most sensitive one tried.
        return float(grid[0])
    return float(max(passing))


def repeated_cv(pipeline, X, y) -> dict:
    """Score the pipeline over many resamplings of the whole dataset.

    A single held-out split of 154 rows is small enough that accuracy moves by more
    than 10 points depending on which rows it happens to contain. Averaging over
    ``CV_FOLDS * CV_REPEATS`` fits gives a far more stable estimate, and reporting
    the spread alongside it says plainly how much of any difference is noise.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE
    )
    scoring = ["roc_auc", "accuracy", "recall", "precision", "f1"]
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    return {
        metric: {
            "mean": round(float(scores[f"test_{metric}"].mean()), 4),
            "std": round(float(scores[f"test_{metric}"].std()), 4),
            "min": round(float(scores[f"test_{metric}"].min()), 4),
            "max": round(float(scores[f"test_{metric}"].max()), 4),
        }
        for metric in scoring
    }


def evaluate(y_true, y_proba, threshold: float) -> dict:
    """Test-set metrics at a given operating point."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": round(threshold, 3),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_splits()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
    print(f"Positive class share: {y_train.mean():.1%} (train)\n")

    leaderboard = {}
    for name, pipeline in candidate_models().items():
        scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        leaderboard[name] = {
            "cv_roc_auc_mean": round(float(scores.mean()), 4),
            "cv_roc_auc_std": round(float(scores.std()), 4),
        }
        print(f"{name:<24} CV ROC-AUC {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_name = max(leaderboard, key=lambda k: leaderboard[k]["cv_roc_auc_mean"])
    best_pipeline = candidate_models()[best_name]
    print(f"\nSelected: {best_name}")

    # Headline numbers: the selected model resampled over the whole dataset.
    X_all = pd.concat([X_train, X_test])
    y_all = pd.concat([y_train, y_test])
    stability = repeated_cv(candidate_models()[best_name], X_all, y_all)

    print(f"\nRepeated CV ({CV_FOLDS} folds x {CV_REPEATS} repeats = "
          f"{CV_FOLDS * CV_REPEATS} fits, whole dataset):")
    for metric, values in stability.items():
        print(f"  {metric:<10} {values['mean']:.3f} +/- {values['std']:.3f}"
              f"   range {values['min']:.3f}-{values['max']:.3f}")

    threshold = best_threshold(best_pipeline, X_train, y_train, cv)
    best_pipeline.fit(X_train, y_train)

    y_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, y_proba, threshold)
    baseline_metrics = evaluate(y_test, y_proba, 0.5)

    print(f"Threshold for >={RECALL_TARGET:.0%} sensitivity: {threshold:.3f}\n")
    print(
        classification_report(
            y_test,
            (y_proba >= threshold).astype(int),
            target_names=["Not diabetic", "Diabetic"],
        )
    )

    joblib.dump(
        {
            "pipeline": best_pipeline,
            "threshold": threshold,
            "features": FEATURES,
            "model_name": best_name,
        },
        MODEL_PATH,
    )

    METRICS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "selected_model": best_name,
                "selection_metric": "cross-validated ROC-AUC",
                "recall_target": RECALL_TARGET,
                "n_train": int(X_train.shape[0]),
                "n_test": int(X_test.shape[0]),
                "cv_leaderboard": leaderboard,
                "repeated_cv": {
                    "description": (
                        f"{CV_FOLDS}-fold x {CV_REPEATS} repeats "
                        f"({CV_FOLDS * CV_REPEATS} fits) over the whole dataset. "
                        "These are the headline numbers: a single 154-row test "
                        "split is too noisy to quote on its own."
                    ),
                    "n_fits": CV_FOLDS * CV_REPEATS,
                    "scores": stability,
                },
                "test_metrics_tuned_threshold": test_metrics,
                "test_metrics_default_threshold": baseline_metrics,
            },
            indent=2,
        )
        + "\n"
    )

    print(f"Model   -> {MODEL_PATH}")
    print(f"Metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
