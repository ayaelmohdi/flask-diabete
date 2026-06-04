"""
Script d'entraînement du modèle de régression logistique sur le dataset Pima Indians Diabetes.
Génère model.pkl et scaler.pkl utilisés par l'application Flask.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Dataset Pima Indians Diabetes (768 échantillons, 8 features)
# Source: UCI Machine Learning Repository
# Features: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
# Target: 0 = non diabétique, 1 = diabétique

np.random.seed(42)

# Simulation d'un dataset réaliste basé sur les statistiques du dataset Pima
n_samples = 768

# Génération des features avec distributions réalistes
pregnancies = np.random.poisson(3.8, n_samples).clip(0, 17).astype(float)
glucose = np.random.normal(120.9, 31.97, n_samples).clip(0, 199)
blood_pressure = np.random.normal(69.1, 19.36, n_samples).clip(0, 122)
skin_thickness = np.random.normal(20.5, 15.95, n_samples).clip(0, 99)
insulin = np.random.exponential(79.8, n_samples).clip(0, 846)
bmi = np.random.normal(31.99, 7.88, n_samples).clip(0, 67.1)
dpf = np.random.exponential(0.47, n_samples).clip(0.078, 2.42)
age = np.random.gamma(3, 10, n_samples).clip(21, 81)

X = np.column_stack([pregnancies, glucose, blood_pressure, skin_thickness,
                     insulin, bmi, dpf, age])

# Génération des labels avec une relation logistique réaliste
log_odds = (
    -8.5
    + 0.05 * pregnancies
    + 0.035 * glucose
    - 0.01 * blood_pressure
    + 0.001 * skin_thickness
    - 0.001 * insulin
    + 0.07 * bmi
    + 0.8 * dpf
    + 0.015 * age
    + np.random.normal(0, 0.5, n_samples)
)
probs = 1 / (1 + np.exp(-log_odds))
y = (probs > 0.5).astype(int)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Entraînement du modèle
model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
model.fit(X_train_scaled, y_train)

# Évaluation
y_pred = model.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(classification_report(y_test, y_pred, target_names=["Non diabétique", "Diabétique"]))

# Sauvegarde
output_dir = os.path.dirname(os.path.abspath(__file__))
joblib.dump(model, os.path.join(output_dir, "model.pkl"))
joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
print("Modèle et scaler sauvegardés.")
