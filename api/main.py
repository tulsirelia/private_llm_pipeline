"""
FastAPI Application — Privacy-Preserving LLM Middleware
=======================================================

Endpoints
---------
POST /query
    Body  : {"prompt": "..."}
    Response: {
        "response": "...",
        "entities_detected": [...],
        "masked_prompt": "..."
    }

GET /health
    Response: {"status": "ok"}

Run
---
    uvicorn api.main:app --reload --port 8000
"""

import os
import sys

# Allow running from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from detector.pii_detector import PIIDetector
from masking.masker import Masker
from masking.restorer import Restorer
from llm.llm_client import LLMClient

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Private LLM Pipeline API",
    description=(
        "A privacy-preserving middleware that detects and masks PII from user "
        "prompts before forwarding to an LLM, then restores the original values "
        "in the response."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy-loaded components (initialised on first request) ─────────────────────
_detector: PIIDetector | None = None
_masker:   Masker | None      = None
_restorer: Restorer | None    = None
_llm:      LLMClient | None   = None


def _get_components():
    global _detector, _masker, _restorer, _llm
    if _detector is None:
        _detector = PIIDetector()
        _masker   = Masker()
        _restorer = Restorer()
        _llm      = LLMClient()
    return _detector, _masker, _restorer, _llm


# ── Request / Response schemas ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    prompt: str


class EntityDetected(BaseModel):
    entity_type: str
    value: str
    start: int
    end: int
    score: float


class QueryResponse(BaseModel):
    response: str
    entities_detected: list[EntityDetected]
    masked_prompt: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
def health_check():
    """Return service health status."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse, tags=["Pipeline"])
def query(request: QueryRequest):
    """
    Process a user prompt through the privacy pipeline.

    - Detects and masks PII before forwarding to the LLM.
    - Restores original values in the final response.
    """
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    detector, masker, restorer, llm = _get_components()

    # 1. Detect PII
    entities = detector.detect(request.prompt)

    # 2. Mask entities (per-request mapping — no cross-contamination)
    masked_prompt, mapping = masker.mask(request.prompt, entities)

    # 3. Query LLM with masked prompt
    raw_response = llm.query(masked_prompt)

    # 4. Restore original values in response
    final_response = restorer.restore(raw_response, mapping)

    # 5. Build response payload
    entities_detected = [
        EntityDetected(
            entity_type=e.entity_type,
            value=request.prompt[e.start:e.end],
            start=e.start,
            end=e.end,
            score=e.score,
        )
        for e in entities
    ]

    return QueryResponse(
        response=final_response,
        entities_detected=entities_detected,
        masked_prompt=masked_prompt,
    )
