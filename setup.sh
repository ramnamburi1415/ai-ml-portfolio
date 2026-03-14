#!/bin/bash
set -e
echo "======================================"
echo "  AI/ML Portfolio Setup"
echo "======================================"

projects=("project1-rag-document-qa" "project2-sentiment-api" "project3-image-classifier" "project4-churn-predictor")

for project in "${projects[@]}"; do
    echo ""
    echo "Setting up $project..."
    python3 -m venv "$project/venv"
    source "$project/venv/bin/activate"
    pip install --upgrade pip -q
    pip install -r "$project/requirements.txt" -q
    deactivate
    echo "  $project ready."
done

echo ""
echo "======================================"
echo "  All projects installed successfully!"
echo "======================================"
echo ""
echo "Quick start:"
echo "  Project 1 (RAG Q&A):        cd project1-rag-document-qa && streamlit run app.py"
echo "  Project 2 (Sentiment API):  cd project2-sentiment-api && uvicorn app:app --reload"
echo "  Project 3 (Image Classifier):cd project3-image-classifier && streamlit run app.py"
echo "  Project 4 (Churn Predictor):cd project4-churn-predictor && python download_data.py && python train_model.py && streamlit run dashboard.py"
