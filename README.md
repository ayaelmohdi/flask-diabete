# DiabèteRisk — Application Flask TP Machine Learning

Application web de prédiction du risque de diabète type 2,  
développée avec Flask et un modèle de régression logistique.

## Structure du projet

```
flask_diabete/
├── app.py                  # Serveur Flask (routes + logique métier)
├── requirements.txt
├── models/
│   ├── train_model.py      # Entraînement du modèle
│   ├── model.pkl           # Modèle sérialisé
│   └── scaler.pkl          # Scaler StandardScaler
└── templates/
    ├── base.html           # Layout commun + CSS
    ├── index.html          # Page d'accueil
    ├── formulaire.html     # Saisie des données patient
    ├── result.html         # Résultats + simulation
    └── historique.html     # Historique des prédictions
```

## Lancement

```bash
pip install -r requirements.txt
python app.py
```

Puis ouvrir : http://localhost:5000

## Fonctionnalités implémentées

### Partie 2 — Fonctionnalités principales
- ✅ 2.1 Formulaire de saisie avec validation (bornes, types, erreurs affichées)
- ✅ 2.2 Prédiction : probabilité + classe prédite via régression logistique
- ✅ 2.3 Interprétation : niveau faible/modéré/élevé + texte explicatif + facteurs d'alerte
- ✅ 2.4 Seuil de décision ajustable (slider 0.1 → 0.9)

### Partie 3 — Fonctionnalités avancées
- ✅ 3.1 Visualisation : jauge (barre de progression animée) avec marqueur du seuil
- ✅ 3.2 Historique : sauvegarde en session Flask, tableau récapitulatif, stats globales
- ✅ 3.3 Simulation : 8 sliders modifiables en temps réel → API JSON `/api/simulate`

## Variables du modèle

| Variable | Description | Plage |
|----------|-------------|-------|
| pregnancies | Nombre de grossesses | 0–20 |
| glucose | Glycémie (mg/dL) | 0–300 |
| blood_pressure | Pression artérielle diastolique (mm Hg) | 0–200 |
| skin_thickness | Épaisseur du pli cutané tricipital (mm) | 0–100 |
| insulin | Insuline sérique 2h (µU/mL) | 0–900 |
| bmi | Indice de masse corporelle (kg/m²) | 0–70 |
| dpf | Diabetes Pedigree Function | 0–3 |
| age | Âge (ans) | 1–120 |
