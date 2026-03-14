"""
app.py — FastAPI Sentiment Analysis API
Model: nlptown/bert-base-multilingual-uncased-sentiment (1-5 star ratings)
Run:   uvicorn app:app --host 0.0.0.0 --port 8000 --reload
Docs:  http://localhost:8000/docs
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import pipeline

# ── App setup ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sentiment Analysis API",
    description="Multilingual sentiment analysis powered by BERT. Returns 1-5 star ratings with confidence scores.",
    version="1.0.0",
    contact={"name": "Ramabhadra Raju Namburi", "email": "ramnamburi1415@gmail.com"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"

STAR_TO_LABEL = {
    "1 star":  "Very Negative",
    "2 stars": "Negative",
    "3 stars": "Neutral",
    "4 stars": "Positive",
    "5 stars": "Very Positive",
}

STAR_TO_SCORE = {
    "1 star": -1.0,
    "2 stars": -0.5,
    "3 stars": 0.0,
    "4 stars": 0.5,
    "5 stars": 1.0,
}


# ── Model loading (cached) ──────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_pipeline():
    """Load and cache the HuggingFace pipeline. Called once on first request."""
    return pipeline(
        "text-classification",
        model=MODEL_NAME,
        top_k=None,  # return all labels with scores
    )


# ── Pydantic schemas ────────────────────────────────────────────────────────
class TextRequest(BaseModel):
    text: Annotated[str, Field(min_length=1, max_length=512, description="Text to analyse")]

    model_config = {"json_schema_extra": {"example": {"text": "This product is absolutely amazing!"}}}


class BatchRequest(BaseModel):
    texts: Annotated[
        list[str],
        Field(min_length=1, max_length=32, description="List of texts (max 32)"),
    ]

    model_config = {
        "json_schema_extra": {
            "example": {"texts": ["Great product!", "Terrible experience.", "It was okay."]}
        }
    }


class SentimentResult(BaseModel):
    text: str
    stars: str
    label: str
    sentiment_score: float
    confidence: float
    all_scores: dict[str, float]
    processing_time_ms: float


class BatchResult(BaseModel):
    results: list[SentimentResult]
    total_texts: int
    total_processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str


# ── Helper ──────────────────────────────────────────────────────────────────
def analyse_single(text: str) -> tuple[SentimentResult, float]:
    """Run inference on a single text string.

    Returns:
        (SentimentResult, elapsed_ms)
    """
    start = time.perf_counter()
    clf = get_pipeline()
    raw = clf(text[:512])[0]   # list of {label, score}
    elapsed = (time.perf_counter() - start) * 1000

    all_scores = {r["label"]: round(r["score"], 4) for r in raw}
    best = max(raw, key=lambda x: x["score"])

    return (
        SentimentResult(
            text=text,
            stars=best["label"],
            label=STAR_TO_LABEL.get(best["label"], best["label"]),
            sentiment_score=STAR_TO_SCORE.get(best["label"], 0.0),
            confidence=round(best["score"], 4),
            all_scores=all_scores,
            processing_time_ms=round(elapsed, 2),
        ),
        elapsed,
    )


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Liveness check — confirms the API and model are ready."""
    return HealthResponse(status="healthy", model=MODEL_NAME, version="1.0.0")


@app.post("/analyze", response_model=SentimentResult, tags=["Sentiment"])
def analyze(request: TextRequest) -> SentimentResult:
    """Analyse the sentiment of a single text string.

    Returns star rating (1-5), human label, confidence, and full score distribution.
    """
    try:
        result, _ = analyse_single(request.text)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/batch", response_model=BatchResult, tags=["Sentiment"])
def batch_analyze(request: BatchRequest) -> BatchResult:
    """Analyse sentiment for a batch of up to 32 texts."""
    batch_start = time.perf_counter()
    results: list[SentimentResult] = []
    try:
        for text in request.texts:
            result, _ = analyse_single(text)
            results.append(result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    total_ms = (time.perf_counter() - batch_start) * 1000
    return BatchResult(
        results=results,
        total_texts=len(results),
        total_processing_time_ms=round(total_ms, 2),
    )


@app.get("/", tags=["System"])
def root() -> dict:
    """API root — returns available endpoints."""
    return {
        "name": "Sentiment Analysis API",
        "endpoints": {
            "GET  /health": "Liveness check",
            "POST /analyze": "Single text sentiment",
            "POST /batch": "Batch sentiment (max 32 texts)",
            "GET  /docs": "Interactive Swagger UI",
        },
    }
