# F1 Race Predictor — Contexte projet

## Stack
- Python 3.11+, FastF1, pandas, numpy, XGBoost, scikit-learn, Streamlit, Plotly, SHAP

## Modes
- **Classique** : FP1 → FP2 → FP3 → Quali → Course
- **Sprint** : FP1 → Sprint Quali → Sprint Race → Quali → Course

## Pipeline mathématique
XGBoost → Sigmoid → Platt Scaling → Softmax inter-pilotes

## Règles absolues
1. **TimeSeriesSplit** uniquement — JAMAIS KFold (data leakage)
2. Train: 2019-2022 | Validation: 2023 | Test: 2024 (JAMAIS touché avant évaluation finale)
3. Docstrings obligatoires (module + fonctions)
4. Features documentées : source, formule, importance estimée
5. NaN gérés explicitement (pas de drop silencieux)
6. XGBoost gère nativement les NaN en mode sprint — ne pas imputer

## Structure
```
f1-predictor/
├── data/raw/           # Cache FastF1
├── data/processed/     # Parquet features
├── src/pipeline/       # classic.py + sprint.py
├── src/features/       # practice.py + qualifying.py + sprint.py + context.py
├── src/models/         # xgboost_model.py + calibration.py + metrics.py
├── src/backtest/       # classic_bt.py + sprint_bt.py
├── models/             # .pkl sérialisés
├── notebooks/
├── tests/
├── scripts/
├── app.py              # Dashboard Streamlit
└── requirements.txt
```

## Signaux
- **T1** : features EL uniquement (pré-qualification)
- **T2** : T1 + features qualifications
- **T3** (sprint only) : T2 + quali course

## Métriques cibles
- Brier Score podium T2 < 0.18
- ROC-AUC podium T2 > 0.80
- Spearman rank > 0.70
- Gain T2 vs T1 : +0.08 ROC-AUC minimum
