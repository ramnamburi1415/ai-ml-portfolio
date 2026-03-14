"""
dashboard.py — Streamlit Churn Predictor Dashboard
3 tabs: EDA · Model Performance · Live Prediction
Run: streamlit run dashboard.py
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

DATA_PATH      = "data/telco_churn.csv"
ARTIFACTS_DIR  = "artifacts"


# ── Data & model loading ─────────────────────────────────────────────────────
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df


@st.cache_resource
def load_artifacts() -> tuple[object, dict, dict]:
    model    = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.joblib"))
    encoders = joblib.load(os.path.join(ARTIFACTS_DIR, "encoders.joblib"))
    with open(os.path.join(ARTIFACTS_DIR, "metadata.json")) as f:
        meta = json.load(f)
    return model, encoders, meta


def check_ready() -> bool:
    return os.path.exists(os.path.join(ARTIFACTS_DIR, "best_model.joblib"))


# ── Header ───────────────────────────────────────────────────────────────────
st.title("📉 Customer Churn Predictor")
st.markdown("Predicts which telecom customers are likely to churn using XGBoost, Random Forest, and Logistic Regression.")

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Run: `python download_data.py` first.")
    st.stop()

df = load_data()
churn_rate = (df["Churn"] == "Yes").mean()

# KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{len(df):,}")
c2.metric("Churned", f"{(df['Churn']=='Yes').sum():,}")
c3.metric("Churn Rate", f"{churn_rate:.1%}")
c4.metric("Retained", f"{(df['Churn']=='No').sum():,}")

st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 EDA", "🏆 Model Performance", "🔮 Predict"])

# ────────────────────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:
        # Churn by Contract Type
        fig = px.histogram(
            df, x="Contract", color="Churn", barmode="group",
            title="Churn by Contract Type",
            color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
        )
        st.plotly_chart(fig, use_container_width=True)

        # Monthly Charges distribution
        fig2 = px.box(
            df, x="Churn", y="MonthlyCharges", color="Churn",
            title="Monthly Charges vs Churn",
            color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        # Churn by Internet Service
        fig3 = px.histogram(
            df, x="InternetService", color="Churn", barmode="group",
            title="Churn by Internet Service",
            color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
        )
        st.plotly_chart(fig3, use_container_width=True)

        # Tenure vs Churn
        fig4 = px.histogram(
            df, x="tenure", color="Churn", nbins=30,
            title="Tenure Distribution by Churn",
            color_discrete_map={"Yes": "#EF553B", "No": "#636EFA"},
        )
        st.plotly_chart(fig4, use_container_width=True)

    # Correlation heatmap (numeric cols)
    numeric_df = df.select_dtypes(include=np.number)
    corr = numeric_df.corr()
    fig5 = px.imshow(corr, text_auto=".2f", title="Feature Correlation Heatmap", aspect="auto")
    st.plotly_chart(fig5, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Model Performance Comparison")

    if not check_ready():
        st.warning("Models not trained yet. Run: `python train_model.py`")
    else:
        _, _, meta = load_artifacts()
        results_df = pd.DataFrame(meta["results"])

        # Bar chart
        fig = px.bar(
            results_df.melt(id_vars="model", value_vars=["accuracy", "f1", "roc_auc"]),
            x="model", y="value", color="variable", barmode="group",
            title="Model Metrics Comparison",
            labels={"value": "Score", "variable": "Metric", "model": "Model"},
        )
        fig.update_yaxes(range=[0.5, 1.0])
        st.plotly_chart(fig, use_container_width=True)

        # Metrics table
        st.dataframe(
            results_df.sort_values("roc_auc", ascending=False)
            .style.highlight_max(subset=["accuracy", "f1", "roc_auc"], color="#C6EFCE")
            .format({"accuracy": "{:.4f}", "f1": "{:.4f}", "roc_auc": "{:.4f}"}),
            use_container_width=True,
        )

        best = results_df.loc[results_df["roc_auc"].idxmax()]
        st.success(f"Best model: **{best['model']}** — ROC-AUC: **{best['roc_auc']:.4f}**")

# ────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Live Churn Prediction")

    if not check_ready():
        st.warning("Models not trained yet. Run: `python train_model.py`")
        st.stop()

    model, encoders, meta = load_artifacts()
    feature_names = meta["feature_names"]

    st.markdown("Fill in the customer profile below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Demographics**")
        gender     = st.selectbox("Gender", ["Male", "Female"])
        senior     = st.selectbox("Senior Citizen", [0, 1])
        partner    = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure     = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.markdown("**Services**")
        phone       = st.selectbox("Phone Service", ["Yes", "No"])
        multi_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet    = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_sec  = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_bak  = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_prot = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_sup    = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        stream_tv   = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        stream_mov  = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    with col3:
        st.markdown("**Billing**")
        contract    = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless   = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment     = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ])
        monthly     = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0)
        total       = st.number_input("Total Charges ($)", min_value=0.0, value=float(monthly * tenure))

    if st.button("Predict Churn", type="primary", use_container_width=True):
        # Build raw row matching training schema
        service_cols = [online_sec, online_bak, device_prot, tech_sup, stream_tv, stream_mov]
        num_services = sum(1 for s in service_cols if s == "Yes")

        raw = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multi_lines, "InternetService": internet,
            "OnlineSecurity": online_sec, "OnlineBackup": online_bak,
            "DeviceProtection": device_prot, "TechSupport": tech_sup,
            "StreamingTV": stream_tv, "StreamingMovies": stream_mov,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
            "AvgMonthlyCharge": total / (tenure + 1),
            "tenure_group": (
                "0-12m" if tenure <= 12 else "13-24m" if tenure <= 24
                else "25-48m" if tenure <= 48 else "49m+"
            ),
            "has_internet": 1 if internet != "No" else 0,
            "num_services": num_services,
        }

        row = pd.DataFrame([raw])
        for col, le in encoders.items():
            if col == "Churn":
                continue
            if col in row.columns:
                try:
                    row[col] = le.transform(row[col].astype(str))
                except ValueError:
                    row[col] = 0

        row = row.reindex(columns=feature_names, fill_value=0)
        proba = model.predict_proba(row)[0][1]
        churn_pct = proba * 100

        # Gauge chart
        gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=churn_pct,
            title={"text": "Churn Probability"},
            delta={"reference": 26.5},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#EF553B" if churn_pct > 50 else "#00CC96"},
                "steps": [
                    {"range": [0, 30],  "color": "#C6EFCE"},
                    {"range": [30, 60], "color": "#FFEB9C"},
                    {"range": [60, 100],"color": "#FFC7CE"},
                ],
                "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 50},
            },
            number={"suffix": "%", "valueformat": ".1f"},
        ))
        st.plotly_chart(gauge, use_container_width=True)

        if churn_pct >= 70:
            st.error(f"HIGH churn risk ({churn_pct:.1f}%) — immediate retention action recommended.")
        elif churn_pct >= 40:
            st.warning(f"MEDIUM churn risk ({churn_pct:.1f}%) — consider a retention offer.")
        else:
            st.success(f"LOW churn risk ({churn_pct:.1f}%) — customer likely to stay.")
