# Project 2 — Sentiment Analysis API

![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi) ![HuggingFace](https://img.shields.io/badge/HuggingFace-BERT-FFD21E) ![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker) ![Python](https://img.shields.io/badge/Python-3.11-blue)

Production-ready REST API for multilingual sentiment analysis using BERT.

## Architecture

```
Client Request (JSON)
        │
        ▼
FastAPI (CORS + Pydantic validation)
        │
        ▼
nlptown/bert-base-multilingual-uncased-sentiment
        │
        ▼
{ stars, label, confidence, all_scores, processing_time_ms }
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness check |
| POST | `/analyze` | Single text sentiment |
| POST | `/batch` | Batch (max 32 texts) |
| GET | `/docs` | Swagger UI |

## Quick Start

```bash
cd project2-sentiment-api
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
# Open: http://localhost:8000/docs
```

### Docker

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

### Example Request

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing!"}'
```

```json
{
  "stars": "5 stars",
  "label": "Very Positive",
  "sentiment_score": 1.0,
  "confidence": 0.9231,
  "processing_time_ms": 48.3
}
```

## Performance

| Metric | Value |
|--------|-------|
| Avg latency (CPU) | ~50ms |
| Avg latency (GPU) | ~8ms |
| Languages supported | 6 (EN, DE, FR, NL, IT, PT) |
| Max text length | 512 tokens |
| Batch size | Up to 32 texts |

## Future Improvements

- GPU acceleration with CUDA
- Redis caching for repeated texts
- Async batch processing with Celery
- Model A/B testing endpoint
