"""
Application Flask — Prédiction du risque de diabète
Architecture MVC : routes / logique métier / templates
"""

from flask import Flask, render_template, request, jsonify, session
import joblib
import numpy as np
import os
import json
from datetime import datetime

app = Flask(__name__)
app.secret_key = "diabete_secret_key_tp"

# ─── Chargement du modèle ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ─── Définition des features ─────────────────────────────────────────────────
FEATURES = [
    {"name": "pregnancies",  "label": "Nombre de grossesses",             "unit": "",       "min": 0,   "max": 20,   "step": 1,    "type": "number"},
    {"name": "glucose",      "label": "Glucose (mg/dL)",                  "unit": "mg/dL",  "min": 0,   "max": 300,  "step": 1,    "type": "number"},
    {"name": "blood_pressure","label": "Pression artérielle (mm Hg)",     "unit": "mm Hg",  "min": 0,   "max": 200,  "step": 1,    "type": "number"},
    {"name": "skin_thickness","label": "Épaisseur cutanée (mm)",          "unit": "mm",     "min": 0,   "max": 100,  "step": 1,    "type": "number"},
    {"name": "insulin",      "label": "Insuline (µU/mL)",                 "unit": "µU/mL",  "min": 0,   "max": 900,  "step": 1,    "type": "number"},
    {"name": "bmi",          "label": "IMC (kg/m²)",                      "unit": "kg/m²",  "min": 0,   "max": 70,   "step": 0.1,  "type": "number"},
    {"name": "dpf",          "label": "Antécédents familiaux (DPF)",      "unit": "",       "min": 0,   "max": 3,    "step": 0.01, "type": "number"},
    {"name": "age",          "label": "Âge",                              "unit": "ans",    "min": 1,   "max": 120,  "step": 1,    "type": "number"},
]

# ─── Logique métier ───────────────────────────────────────────────────────────
def get_risk_level(probability):
    if probability < 0.30:
        return "faible", "#22c55e", "Risque faible"
    elif probability < 0.60:
        return "modéré", "#f59e0b", "Risque modéré"
    else:
        return "élevé", "#ef4444", "Risque élevé"

def get_interpretation(probability, risk_level, features_dict):
    if risk_level == "faible":
        msg = (
            "Les paramètres biologiques de ce patient sont dans des plages normales. "
            "Le risque de développer un diabète de type 2 est faible selon le modèle. "
            "Un suivi annuel de routine est recommandé."
        )
    elif risk_level == "modéré":
        msg = (
            "Certains paramètres méritent attention. Un suivi médical renforcé est conseillé, "
            "notamment un bilan glycémique approfondi. Des mesures préventives (alimentation, activité physique) "
            "peuvent réduire significativement ce risque."
        )
    else:
        msg = (
            "Plusieurs indicateurs biologiques sont en dehors des plages normales. "
            "Une consultation médicale urgente est fortement recommandée pour un diagnostic approfondi. "
            "Un traitement préventif ou curatif doit être envisagé."
        )

    # Facteurs aggravants
    warnings = []
    if features_dict.get("glucose", 0) > 140:
        warnings.append("glycémie élevée")
    if features_dict.get("bmi", 0) > 30:
        warnings.append("IMC en surpoids/obésité")
    if features_dict.get("age", 0) > 45:
        warnings.append("âge > 45 ans")
    if features_dict.get("dpf", 0) > 0.5:
        warnings.append("antécédents familiaux significatifs")

    return msg, warnings

def predict(features_values, threshold=0.5):
    """Effectue la prédiction et renvoie un dict structuré."""
    X = np.array(features_values).reshape(1, -1)
    X_scaled = scaler.transform(X)
    probability = float(model.predict_proba(X_scaled)[0][1])
    predicted_class = int(probability >= threshold)
    risk_level, risk_color, risk_label = get_risk_level(probability)

    features_dict = {FEATURES[i]["name"]: features_values[i] for i in range(len(FEATURES))}
    interpretation, warnings = get_interpretation(probability, risk_level, features_dict)

    return {
        "probability": round(probability * 100, 1),
        "predicted_class": predicted_class,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "risk_label": risk_label,
        "interpretation": interpretation,
        "warnings": warnings,
        "threshold": threshold,
        "timestamp": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "features": features_dict,
    }

def validate_inputs(form_data):
    """Valide les données du formulaire, retourne (values, errors)."""
    values = []
    errors = {}
    for f in FEATURES:
        raw = form_data.get(f["name"], "").strip()
        if raw == "":
            errors[f["name"]] = f"Le champ « {f['label']} » est obligatoire."
            continue
        try:
            val = float(raw)
        except ValueError:
            errors[f["name"]] = f"« {f['label']} » doit être un nombre."
            continue
        if val < f["min"] or val > f["max"]:
            errors[f["name"]] = f"Valeur hors plage [{f['min']} – {f['max']}]."
            continue
        values.append(val)
    return values, errors

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/formulaire")
def formulaire():
    return render_template("formulaire.html", features=FEATURES)

@app.route("/predict", methods=["POST"])
def predict_route():
    threshold = float(request.form.get("threshold", 0.5))
    threshold = max(0.1, min(0.9, threshold))

    values, errors = validate_inputs(request.form)

    if errors:
        return render_template("formulaire.html", features=FEATURES, errors=errors, form_data=request.form)

    result = predict(values, threshold)

    # Historique en session
    history = session.get("history", [])
    history.insert(0, result)
    session["history"] = history[:20]  # 20 dernières entrées max

    return render_template("result.html", result=result, features=FEATURES)

@app.route("/historique")
def historique():
    history = session.get("history", [])
    return render_template("historique.html", history=history)

@app.route("/api/simulate", methods=["POST"])
def simulate():
    """API JSON pour la simulation de scénarios (Section 3.3)."""
    data = request.get_json()
    if not data:
        return jsonify({"error": "Données manquantes"}), 400

    try:
        threshold = float(data.get("threshold", 0.5))
        values = [float(data.get(f["name"], 0)) for f in FEATURES]
        result = predict(values, threshold)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/clear_history", methods=["POST"])
def clear_history():
    session.pop("history", None)
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
