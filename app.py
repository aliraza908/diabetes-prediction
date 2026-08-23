"""Flask front end for the diabetes risk model.

Run with:  python app.py       (then open http://127.0.0.1:5000)

Serves an HTML form for humans and a JSON endpoint for programmatic callers.
Both share the same validation and scoring code in ``src.predict``.
"""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from src.config import FEATURE_META, FEATURES
from src.predict import ModelNotTrained, predict

app = Flask(__name__)

# Example of a record the model scores as high risk, used to prefill the form so
# the page is usable without hunting for plausible values.
SAMPLE = {
    "Pregnancies": 6,
    "Glucose": 148,
    "BloodPressure": 72,
    "SkinThickness": 35,
    "Insulin": 130,
    "BMI": 33.6,
    "DiabetesPedigreeFunction": 0.627,
    "Age": 50,
}

FIELDS = [
    {"name": n, "label": FEATURE_META[n][0], "unit": FEATURE_META[n][1],
     "min": FEATURE_META[n][2], "max": FEATURE_META[n][3]}
    for n in FEATURES
]


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html", fields=FIELDS, values=SAMPLE)

    submitted = request.form.to_dict()
    try:
        result = predict(submitted)
    except ModelNotTrained as exc:
        return render_template(
            "index.html", fields=FIELDS, values=submitted, error=str(exc)
        ), 503
    except ValueError as exc:
        return render_template(
            "index.html", fields=FIELDS, values=submitted, error=str(exc)
        ), 400

    return render_template(
        "index.html", fields=FIELDS, values=submitted, result=result
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint. Expects an object with the eight feature names as keys."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        return jsonify(predict(payload))
    except ModelNotTrained as exc:
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/health")
def health():
    """Liveness probe that also reports whether the model loaded."""
    try:
        predict(SAMPLE)
    except ModelNotTrained as exc:
        return jsonify({"status": "degraded", "detail": str(exc)}), 503
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
