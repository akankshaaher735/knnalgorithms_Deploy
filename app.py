"""
Violet Pulse - heart disease risk check (Flask + KNN)

Run locally:   python app.py
On Render:     gunicorn app:app
"""
import os
import pickle

import pandas as pd
from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knnmodel.pkl")

# Loaded once at start-up (only unpickle files you created or trust).
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)
K = int(model.n_neighbors)

# Allowed ranges / values for every feature, in the model's training encoding.
NUMERIC = {
    "Age": (18, 100),
    "RestingBP": (0, 250),
    "Cholesterol": (0, 700),
    "MaxHR": (40, 230),
    "Oldpeak": (-3.0, 7.0),
}
CATEGORICAL = {
    "Sex": {0, 1},               # 0 = Female, 1 = Male
    "ChestPainType": {0, 1, 2, 3},  # 0 ASY, 1 ATA, 2 NAP, 3 TA
    "FastingBS": {0, 1},         # 1 = fasting blood sugar > 120 mg/dl
    "RestingECG": {0, 1, 2},     # 0 LVH, 1 Normal, 2 ST
    "ExerciseAngina": {0, 1},    # 1 = Yes
    "ST_Slope": {0, 1, 2},       # 0 Down, 1 Flat, 2 Up
}

app = Flask(__name__)


def parse_payload(data):
    """Validate the request and return a one-row DataFrame in model order."""
    row = {}
    for name in FEATURES:
        if name not in data or data[name] in ("", None):
            raise ValueError(f"{name} is missing.")
        try:
            value = float(data[name])
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number.")
        if name in NUMERIC:
            low, high = NUMERIC[name]
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
        elif int(value) not in CATEGORICAL[name]:
            raise ValueError(f"{name} has an unsupported value.")
        row[name] = value
    return pd.DataFrame([row], columns=FEATURES)


@app.get("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/predict")
def predict():
    try:
        X = parse_payload(request.get_json(force=True, silent=True) or {})
    except ValueError as err:
        return jsonify(error=str(err)), 400

    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    share = float(proba[classes.index(1)])          # share of neighbours with disease
    votes = int(round(share * K))
    return jsonify(
        prediction=int(model.predict(X)[0]),
        votes=votes,
        k=K,
    )


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Violet Pulse · Heart disease risk check</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Figtree:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {
  --plum:      #1B0F2E;   /* deepest ink, side panel */
  --plum-2:    #2A1747;   /* raised surface on plum */
  --amethyst:  #6D3FC9;   /* primary action */
  --amethyst-d:#552FA3;
  --orchid:    #B58CF5;   /* highlights on dark */
  --mist:      #EFE8FB;   /* soft fills */
  --foxglove:  #F8F5FD;   /* page background */
  --heather:   #6F6290;   /* secondary text */
  --line:      #D9CCF2;
  --berry:     #C2185B;   /* elevated result */
  --ink:       #241538;
  --display: "Bricolage Grotesque", "Segoe UI", sans-serif;
  --body: "Figtree", "Segoe UI", system-ui, sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; }
body {
  font-family: var(--body);
  color: var(--ink);
  background: var(--foxglove);
  line-height: 1.5;
}
.shell {
  min-height: 100vh;
  display: grid;
  grid-template-columns: minmax(320px, 5fr) 7fr;
  gap: 0;
}

/* ---------- left panel ---------- */
.side {
  background: var(--plum);
  color: #F3ECFF;
  padding: 48px 44px;
  position: sticky;
  top: 0;
  height: 100vh;
  display: flex;
  flex-direction: column;
  gap: 28px;
  overflow: hidden;
  border-radius: 0 36px 36px 0;
}
.side::before {
  content: "";
  position: absolute;
  width: 420px; height: 420px;
  right: -180px; bottom: -160px;
  background: radial-gradient(circle at 40% 40%, rgba(181,140,245,.35), rgba(109,63,201,0) 65%);
  pointer-events: none;
}
.brand { font-family: var(--display); font-weight: 800; font-size: 1.05rem; letter-spacing: .01em; color: var(--orchid); }
h1 {
  font-family: var(--display);
  font-weight: 800;
  font-size: clamp(2rem, 3.4vw, 3.1rem);
  line-height: 1.02;
  letter-spacing: -.02em;
  margin: 0;
}
.lede { margin: 0; color: #CDBFE8; max-width: 34ch; }

.ecg { width: 100%; height: auto; display: block; margin-top: auto; }
.ecg path { fill: none; stroke: var(--orchid); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round; opacity: .45; }
.ecg.live path { opacity: 1; stroke-dasharray: 1000; stroke-dashoffset: 1000; animation: trace 1.6s ease-out forwards; }
.ecg.high path { stroke: #FF7FB6; }
@keyframes trace { to { stroke-dashoffset: 0; } }

.result { background: var(--plum-2); border-radius: 22px; padding: 22px 24px; min-height: 150px; position: relative; z-index: 1; }
.result h2 { font-family: var(--display); font-size: 1.35rem; margin: 0 0 6px; line-height: 1.15; }
.result p { margin: 0; color: #CDBFE8; font-size: .95rem; }
.result .fine { margin-top: 14px; font-size: .8rem; color: #A99BC9; }
.dots { display: flex; gap: 10px; margin: 14px 0 12px; }
.dot {
  width: 26px; height: 26px; border-radius: 50%;
  border: 2px solid var(--orchid); background: transparent;
}
.dot.on { background: var(--orchid); }
.high .dot, .result.high .dot { border-color: #FF7FB6; }
.result.high .dot.on { background: #FF7FB6; }
.result.high h2 { color: #FFB3D4; }
.result.low h2 { color: #D9C2FF; }
.err { color: #FFB3D4; }

/* ---------- form ---------- */
.main { padding: 56px clamp(24px, 5vw, 72px) 72px; max-width: 860px; }
.main h2.title { font-family: var(--display); font-size: 1.6rem; margin: 0 0 4px; letter-spacing: -.01em; }
.main .sub { color: var(--heather); margin: 0 0 32px; }

fieldset { border: 0; padding: 0; margin: 0 0 34px; min-width: 0; }
legend {
  font-family: var(--display); font-weight: 600; font-size: 1.05rem;
  padding: 0 0 12px; margin-bottom: 4px; width: 100%;
  border-bottom: 2px solid var(--line);
  color: var(--amethyst-d);
}
.grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px 22px; margin-top: 18px; }
.field { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.field.wide { grid-column: 1 / -1; }
label, .lab { font-weight: 600; font-size: .92rem; }
.hint { color: var(--heather); font-size: .8rem; font-weight: 400; }

input[type=number], select {
  font: inherit; color: var(--ink);
  width: 100%;
  padding: 11px 13px;
  background: #fff;
  border: 1.5px solid var(--line);
  border-radius: 10px;
  transition: border-color .15s, box-shadow .15s;
}
select { appearance: none; background-image: linear-gradient(45deg, transparent 50%, var(--amethyst) 50%), linear-gradient(135deg, var(--amethyst) 50%, transparent 50%); background-position: calc(100% - 18px) 52%, calc(100% - 12px) 52%; background-size: 6px 6px; background-repeat: no-repeat; padding-right: 34px; }
input:focus, select:focus { outline: none; border-color: var(--amethyst); box-shadow: 0 0 0 4px rgba(109,63,201,.16); }

.seg { display: inline-flex; background: var(--mist); border-radius: 999px; padding: 4px; gap: 2px; width: fit-content; }
.seg input { position: absolute; opacity: 0; pointer-events: none; }
.seg label {
  padding: 8px 20px; border-radius: 999px; cursor: pointer;
  font-weight: 500; font-size: .92rem; color: var(--heather);
  transition: background .15s, color .15s;
}
.seg input:checked + label { background: var(--amethyst); color: #fff; font-weight: 600; }
.seg input:focus-visible + label { outline: 3px solid rgba(109,63,201,.35); outline-offset: 2px; }

button {
  font: inherit; font-family: var(--display); font-weight: 700; font-size: 1.05rem;
  color: #fff; background: var(--amethyst);
  border: 0; border-radius: 14px; padding: 15px 30px; cursor: pointer;
  box-shadow: 0 10px 24px -10px rgba(109,63,201,.7);
  transition: background .15s, transform .1s;
}
button:hover { background: var(--amethyst-d); }
button:active { transform: translateY(1px); }
button:focus-visible { outline: 3px solid rgba(109,63,201,.4); outline-offset: 3px; }
button[disabled] { opacity: .6; cursor: progress; }

/* ---------- small screens ---------- */
@media (max-width: 860px) {
  .shell { grid-template-columns: 1fr; }
  .side { position: relative; height: auto; border-radius: 0 0 32px 32px; padding: 36px 24px 28px; }
  .ecg { margin-top: 0; }
  .main { padding-top: 36px; }
}
@media (max-width: 520px) { .grid { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) {
  .ecg.live path { animation: none; stroke-dashoffset: 0; }
  * { transition: none !important; }
}
</style>
</head>
<body>
<div class="shell">

  <aside class="side">
    <div class="brand">Violet Pulse</div>
    <h1>Heart disease risk check</h1>
    <p class="lede">Enter 11 health details. A nearest-neighbour model compares you with 734 patients and shows how the five closest matches were diagnosed.</p>

    <div class="result" id="result" aria-live="polite">
      <h2>Your result appears here</h2>
      <p>Fill in the form and select Check my risk.</p>
    </div>

    <svg class="ecg" id="ecg" viewBox="0 0 600 120" aria-hidden="true">
      <path pathLength="1000" d="M0 70 H80 L92 62 L104 70 H150 L162 78 L176 14 L192 104 L204 70 H260 Q282 40 304 70 H380 L392 62 L404 70 H450 L462 78 L476 14 L492 104 L504 70 H560 Q582 40 600 70"/>
    </svg>
  </aside>

  <main class="main">
    <h2 class="title">Patient details</h2>
    <p class="sub">All fields are required. Use the values from a recent check-up.</p>

    <form id="form" novalidate>
      <fieldset>
        <legend>About you</legend>
        <div class="grid">
          <div class="field">
            <label for="Age">Age</label>
            <input type="number" id="Age" name="Age" min="18" max="100" step="1" placeholder="e.g. 54" required>
            <span class="hint">Years</span>
          </div>
          <div class="field">
            <span class="lab" id="sexLab">Sex</span>
            <div class="seg" role="radiogroup" aria-labelledby="sexLab">
              <input type="radio" name="Sex" id="sex0" value="0" required><label for="sex0">Female</label>
              <input type="radio" name="Sex" id="sex1" value="1"><label for="sex1">Male</label>
            </div>
          </div>
          <div class="field wide">
            <label for="ChestPainType">Chest pain type</label>
            <select id="ChestPainType" name="ChestPainType" required>
              <option value="" disabled selected>Select one</option>
              <option value="0">Asymptomatic (no chest pain)</option>
              <option value="1">Atypical angina</option>
              <option value="2">Non-anginal pain</option>
              <option value="3">Typical angina</option>
            </select>
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>Resting measurements</legend>
        <div class="grid">
          <div class="field">
            <label for="RestingBP">Resting blood pressure</label>
            <input type="number" id="RestingBP" name="RestingBP" min="0" max="250" step="1" placeholder="e.g. 130" required>
            <span class="hint">mm Hg</span>
          </div>
          <div class="field">
            <label for="Cholesterol">Serum cholesterol</label>
            <input type="number" id="Cholesterol" name="Cholesterol" min="0" max="700" step="1" placeholder="e.g. 240" required>
            <span class="hint">mg/dl</span>
          </div>
          <div class="field">
            <span class="lab" id="fbsLab">Fasting blood sugar above 120 mg/dl</span>
            <div class="seg" role="radiogroup" aria-labelledby="fbsLab">
              <input type="radio" name="FastingBS" id="fbs0" value="0" required><label for="fbs0">No</label>
              <input type="radio" name="FastingBS" id="fbs1" value="1"><label for="fbs1">Yes</label>
            </div>
          </div>
          <div class="field">
            <label for="RestingECG">Resting ECG</label>
            <select id="RestingECG" name="RestingECG" required>
              <option value="" disabled selected>Select one</option>
              <option value="1">Normal</option>
              <option value="2">ST-T wave abnormality</option>
              <option value="0">Left ventricular hypertrophy</option>
            </select>
          </div>
        </div>
      </fieldset>

      <fieldset>
        <legend>During exercise</legend>
        <div class="grid">
          <div class="field">
            <label for="MaxHR">Maximum heart rate</label>
            <input type="number" id="MaxHR" name="MaxHR" min="40" max="230" step="1" placeholder="e.g. 150" required>
            <span class="hint">Beats per minute</span>
          </div>
          <div class="field">
            <label for="Oldpeak">ST depression (Oldpeak)</label>
            <input type="number" id="Oldpeak" name="Oldpeak" min="-3" max="7" step="0.1" placeholder="e.g. 1.2" required>
            <span class="hint">Measured against rest on the exercise ECG</span>
          </div>
          <div class="field">
            <span class="lab" id="anginaLab">Chest pain during exercise</span>
            <div class="seg" role="radiogroup" aria-labelledby="anginaLab">
              <input type="radio" name="ExerciseAngina" id="ang0" value="0" required><label for="ang0">No</label>
              <input type="radio" name="ExerciseAngina" id="ang1" value="1"><label for="ang1">Yes</label>
            </div>
          </div>
          <div class="field">
            <label for="ST_Slope">Slope of the ST segment</label>
            <select id="ST_Slope" name="ST_Slope" required>
              <option value="" disabled selected>Select one</option>
              <option value="2">Upsloping</option>
              <option value="1">Flat</option>
              <option value="0">Downsloping</option>
            </select>
          </div>
        </div>
      </fieldset>

      <button type="submit" id="go">Check my risk</button>
    </form>
  </main>
</div>

<script>
const form = document.getElementById("form");
const box = document.getElementById("result");
const ecg = document.getElementById("ecg");
const btn = document.getElementById("go");

function show(html, cls) {
  box.className = "result" + (cls ? " " + cls : "");
  box.innerHTML = html;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!form.checkValidity()) {
    form.reportValidity();
    return;
  }
  const payload = Object.fromEntries(new FormData(form).entries());
  btn.disabled = true;
  btn.textContent = "Checking…";
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");

    const high = data.prediction === 1;
    const dots = Array.from({ length: data.k }, (_, i) =>
      `<span class="dot${i < data.votes ? " on" : ""}"></span>`).join("");
    show(
      `<h2>${high ? "Elevated risk pattern" : "Lower risk pattern"}</h2>
       <div class="dots" aria-hidden="true">${dots}</div>
       <p>${data.votes} of ${data.k} closest patients in the training data had heart disease.</p>
       <p class="fine">Educational project, not a medical diagnosis. Talk to a doctor about any health concern.</p>`,
      high ? "high" : "low"
    );
    ecg.setAttribute("class", "ecg live" + (high ? " high" : ""));
    ecg.getBoundingClientRect(); // restart the trace animation
    if (window.matchMedia("(max-width: 860px)").matches) {
      box.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  } catch (err) {
    show(`<h2 class="err">Could not get a result</h2><p>${err.message}</p>`, "");
  } finally {
    btn.disabled = false;
    btn.textContent = "Check my risk";
  }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
