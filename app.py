import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = joblib.load(Path(__file__).parent / "random_forest.pkl")

# Label-encoded in alphabetical order (option position = encoded value).
# Change these lists if your training notebook encoded them differently.
CHOICES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}
NUMBERS = {  # name: (min, max, step, example)
    "Age": (18, 85, 1, 45),
    "Billing Amount": (-2000, 55000, 0.01, 25000),
}
FEATURES = list(model.feature_names_in_)

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Result Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;background:#e9f0f3;color:#102a43;font:15px/1.5 Sora,system-ui,sans-serif}
header{background:#0b3c49;color:#fff;padding:40px 20px 90px}
.wrap{max-width:980px;margin:auto}
h1{margin:0 0 6px;font-size:clamp(26px,5vw,40px)}
header p{margin:0;color:#b8dbd9}
main{display:grid;grid-template-columns:1.6fr 1fr;gap:20px;margin-top:-55px;padding:0 20px 30px}
section{background:#fff;border-radius:14px;padding:26px;box-shadow:0 12px 30px #0b3c491a}
h2{margin:0 0 18px;font-size:19px}
form{display:grid;grid-template-columns:1fr 1fr;gap:16px}
label{font-weight:600;font-size:13px}
input,select{display:block;width:100%;margin-top:6px;padding:11px;border:1px solid #bccdd6;border-radius:8px;font:inherit;background:#f8fbfc;color:inherit}
:focus-visible{outline:3px solid #f2a541;outline-offset:1px}
button{grid-column:1/-1;padding:14px;border:0;border-radius:8px;background:#0f766e;color:#fff;font:600 16px Sora,sans-serif;cursor:pointer}
button:hover{background:#0b5f59}
.verdict{font-size:30px;font-weight:700;margin:0 0 20px;color:#0f766e}
.bar{height:10px;background:#e3ecef;border-radius:9px;margin:5px 0 14px;overflow:hidden}
.bar i{display:block;height:100%;background:#0f766e}
.row{display:flex;justify-content:space-between}
.note{font-size:12px;color:#52677a;border-top:1px solid #d9e4e9;padding-top:12px}
.error{color:#a61b1b}
@media(max-width:720px){main{grid-template-columns:1fr}form{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><div class="wrap"><h1>Test Result Predictor</h1><p>Enter admission details to estimate the test result category.</p></div></header>
<main class="wrap">
<section>
<h2>Patient details</h2>
<form method="post" action="/#result">
{% for name in features %}
<label>{{ name }}
{% if name in choices %}
<select name="{{ name }}" required>
<option value="">Select</option>
{% for c in choices[name] %}<option {% if values.get(name) == c %}selected{% endif %}>{{ c }}</option>{% endfor %}
</select>
{% else %}
{% set n = numbers[name] %}
<input type="number" name="{{ name }}" min="{{ n[0] }}" max="{{ n[1] }}" step="{{ n[2] }}" value="{{ values.get(name, n[3]) }}" required>
{% endif %}
</label>
{% endfor %}
<button>Predict result</button>
</form>
</section>
<section id="result" aria-live="polite">
<h2>Prediction</h2>
{% if error %}<p class="error">{{ error }}</p>
{% elif result %}
<p class="verdict">{{ result }}</p>
{% for label, pct in scores %}
<div class="row"><span>{{ label }}</span><b>{{ pct }}%</b></div>
<div class="bar"><i style="width:{{ pct }}%"></i></div>
{% endfor %}
{% else %}<p>Fill in the details and select Predict result.</p>{% endif %}
<p class="note">For learning and demonstration only. This is not medical advice or a diagnosis.</p>
</section>
</main>
</body>
</html>"""


def parse(form):
    row = {}
    for name in FEATURES:
        raw = form.get(name, "")
        if name in CHOICES:
            if raw not in CHOICES[name]:
                raise ValueError(f"Choose a value for {name}.")
            row[name] = CHOICES[name].index(raw)
        else:
            low, high = NUMBERS[name][:2]
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"Enter a number for {name}.")
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
            row[name] = value
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    scores = []
    if request.method == "POST":
        try:
            probs = model.predict_proba(parse(request.form))[0]
            scores = [(str(c), round(float(p) * 100, 1)) for c, p in zip(model.classes_, probs)]
            result = max(scores, key=lambda s: s[1])[0]
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, features=FEATURES, choices=CHOICES, numbers=NUMBERS,
                                  values=request.form, result=result, scores=scores, error=error)


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
