FROM python:3.11-slim

WORKDIR /app

# Install deps first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download model so container starts fast
RUN python -c "from transformers import pipeline; pipeline('text-classification', model='nlptown/bert-base-multilingual-uncased-sentiment')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
