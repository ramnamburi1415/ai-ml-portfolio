"""
download_data.py
Generates a realistic synthetic Telco customer churn dataset (7,043 rows).
Run: python download_data.py
Output: data/telco_churn.csv
"""

from __future__ import annotations

import os
import random
import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 7043
OUTPUT_DIR = "data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "telco_churn.csv")


def generate_churn_dataset(n: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Generate a synthetic Telco churn dataset with realistic patterns.

    Args:
        n:    Number of customer rows.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame matching the IBM Telco Churn schema.
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)

    customer_ids = [f"CUST-{i:05d}" for i in range(1, n + 1)]
    gender = rng.choice(["Male", "Female"], size=n)
    senior = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n)
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.3, 0.7])

    tenure = rng.integers(0, 73, size=n)

    phone = rng.choice(["Yes", "No"], size=n, p=[0.9, 0.1])
    multi_lines = np.where(phone == "No", "No phone service",
                           rng.choice(["Yes", "No"], size=n))

    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n, p=[0.34, 0.44, 0.22])
    no_internet = internet == "No"

    def internet_service(opts):
        return np.where(no_internet, "No internet service", rng.choice(opts, size=n))

    online_security  = internet_service(["Yes", "No"])
    online_backup    = internet_service(["Yes", "No"])
    device_protect   = internet_service(["Yes", "No"])
    tech_support     = internet_service(["Yes", "No"])
    streaming_tv     = internet_service(["Yes", "No"])
    streaming_movies = internet_service(["Yes", "No"])

    contract       = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.21, 0.24])
    paperless      = rng.choice(["Yes", "No"], size=n)
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=n, p=[0.34, 0.23, 0.22, 0.21],
    )

    # Monthly charges: fiber is more expensive
    monthly = np.where(
        internet == "Fiber optic",
        rng.uniform(70, 110, size=n),
        np.where(internet == "DSL", rng.uniform(25, 70, size=n), rng.uniform(18, 30, size=n)),
    ).round(2)

    total = (monthly * tenure + rng.uniform(0, 50, size=n)).round(2)

    # Churn: higher probability for month-to-month, fiber, high charges, low tenure
    churn_prob = (
        0.05
        + 0.20 * (contract == "Month-to-month")
        + 0.10 * (internet == "Fiber optic")
        + 0.10 * (tenure < 12)
        + 0.05 * (monthly > 80)
        - 0.05 * (tenure > 48)
        - 0.05 * (partner == "Yes")
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.85)
    churn = np.where(rng.random(size=n) < churn_prob, "Yes", "No")

    return pd.DataFrame({
        "customerID":        customer_ids,
        "gender":            gender,
        "SeniorCitizen":     senior,
        "Partner":           partner,
        "Dependents":        dependents,
        "tenure":            tenure,
        "PhoneService":      phone,
        "MultipleLines":     multi_lines,
        "InternetService":   internet,
        "OnlineSecurity":    online_security,
        "OnlineBackup":      online_backup,
        "DeviceProtection":  device_protect,
        "TechSupport":       tech_support,
        "StreamingTV":       streaming_tv,
        "StreamingMovies":   streaming_movies,
        "Contract":          contract,
        "PaperlessBilling":  paperless,
        "PaymentMethod":     payment_method,
        "MonthlyCharges":    monthly,
        "TotalCharges":      total,
        "Churn":             churn,
    })


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = generate_churn_dataset()
    df.to_csv(OUTPUT_FILE, index=False)
    churn_rate = (df["Churn"] == "Yes").mean()
    print(f"Dataset saved: {OUTPUT_FILE}")
    print(f"Rows: {len(df):,}  |  Churn rate: {churn_rate:.1%}")
