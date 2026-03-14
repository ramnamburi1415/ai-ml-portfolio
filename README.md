# AI / ML Portfolio

> End-to-end machine-learning projects spanning NLP, Computer Vision, and Predictive Analytics — built with production-ready code and modern ML stacks.

**Author:** Ramabhadra Raju Namburi
**Contact:** ramnamburi1415@gmail.com

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python) ![LangChain](https://img.shields.io/badge/LangChain-0.2-green) ![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi) ![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?logo=streamlit) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00?logo=tensorflow) ![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)

---

## Projects

| # | Project | Stack | Live Demo |
|---|---------|-------|-----------|
| 1 | [RAG Document Q&A](#project-1--rag-document-qa) | LangChain · OpenAI · ChromaDB · Streamlit | `streamlit run app.py` |
| 2 | [Sentiment Analysis API](#project-2--sentiment-analysis-api) | FastAPI · HuggingFace · BERT · Docker | `uvicorn app:app` |
| 3 | [Image Classifier](#project-3--image-classifier) | TensorFlow · ResNet50 · MobileNetV2 · Streamlit | `streamlit run app.py` |
| 4 | [Customer Churn Predictor](#project-4--customer-churn-predictor) | XGBoost · Scikit-learn · Plotly · Streamlit | `streamlit run dashboard.py` |

---

## Project 1 — RAG Document Q&A

Ask natural-language questions against any PDF using Retrieval-Augmented Generation.

**Stack:** LangChain · OpenAI GPT-4 · ChromaDB · Streamlit
**Folder:** [`project1-rag-document-qa/`](project1-rag-document-qa/)

```
User PDF → Text Chunks → Embeddings → ChromaDB
                                          ↓
            Question → Retriever → Relevant Chunks → GPT-4 → Answer
```

---

## Project 2 — Sentiment Analysis API

Production-ready REST API serving multilingual sentiment analysis via BERT.

**Stack:** FastAPI · HuggingFace Transformers · Docker
**Folder:** [`project2-sentiment-api/`](project2-sentiment-api/)

---

## Project 3 — Image Classifier

Dual-model image classification with ResNet50 and MobileNetV2, top-5 predictions with confidence bars.

**Stack:** TensorFlow · Keras · Streamlit
**Folder:** [`project3-image-classifier/`](project3-image-classifier/)

---

## Project 4 — Customer Churn Predictor

3-model ML pipeline (Logistic Regression, Random Forest, XGBoost) with EDA dashboard and live prediction form.

**Stack:** XGBoost · Scikit-learn · Plotly · Streamlit
**Folder:** [`project4-churn-predictor/`](project4-churn-predictor/)

---

## Quick Start

```bash
# Clone
git clone https://github.com/ram-namburi/ai-ml-portfolio
cd ai-ml-portfolio

# Install all projects at once
chmod +x setup.sh && ./setup.sh
```

---

## Skills Demonstrated

| Area | Technologies |
|------|-------------|
| NLP / LLMs | LangChain, OpenAI, HuggingFace, BERT, RAG |
| Computer Vision | TensorFlow, ResNet50, MobileNetV2, Transfer Learning |
| ML / Predictive | XGBoost, Scikit-learn, Feature Engineering |
| APIs | FastAPI, REST, Pydantic, Docker |
| Dashboards | Streamlit, Plotly |
| MLOps | joblib, ChromaDB, model versioning |
