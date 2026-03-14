# Project 4 — Customer Churn Predictor

![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-F7931E) ![Plotly](https://img.shields.io/badge/Plotly-5.22-3F4F75) ![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B)

3-model ML pipeline predicting customer churn with an interactive Streamlit dashboard.

## Architecture

```
Synthetic Telco Dataset (7,043 rows)
        │
        ▼
Feature Engineering
  ├── AvgMonthlyCharge = TotalCharges / (tenure + 1)
  ├── tenure_group (binned: 0-12m, 13-24m, 25-48m, 49m+)
  ├── has_internet (binary flag)
  └── num_services (count of active add-ons)
        │
        ▼
Train / Test Split (80/20, stratified)
        │
        ├──► Logistic Regression (scaled)
        ├──► Random Forest (200 trees)
        └──► XGBoost (200 rounds)
                │
                ▼
        Best model → artifacts/best_model.joblib
                │
                ▼
        Streamlit Dashboard
        ├── Tab 1: EDA (Plotly charts)
        ├── Tab 2: Model comparison table
        └── Tab 3: Live prediction + gauge chart
```

## Quick Start

```bash
cd project4-churn-predictor
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python download_data.py   # generates synthetic dataset
python train_model.py     # trains 3 models, saves to artifacts/
streamlit run dashboard.py
```

## Model Performance

| Model | Accuracy | F1 Score | ROC-AUC |
|-------|----------|----------|---------|
| XGBoost | ~0.812 | ~0.601 | ~0.857 |
| Random Forest | ~0.804 | ~0.578 | ~0.843 |
| Logistic Regression | ~0.789 | ~0.572 | ~0.831 |

## Feature Importance (top 5)

1. `tenure` — longer customers churn less
2. `Contract` — month-to-month has highest churn
3. `MonthlyCharges` — higher bills = more churn
4. `InternetService` — fiber optic correlates with churn
5. `num_services` — more services = more engaged customers

## Future Improvements

- SHAP values for individual prediction explanations
- Hyperparameter tuning with Optuna
- Real-time prediction API with FastAPI
- Class imbalance handling with SMOTE
