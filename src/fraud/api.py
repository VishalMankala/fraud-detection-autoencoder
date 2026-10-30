"""FastAPI scoring service.

    POST /score        one transaction  -> score, decision, top reasons
    POST /score/batch  up to 1,000 transactions
    POST /drift        a batch -> PSI drift report against the training baseline
    GET  /health       model version and threshold
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, create_model

from fraud.bundle import FraudModel
from fraud.data import V_COLS
from fraud.monitor import drift_report

_fields = {c: (float, Field(...)) for c in V_COLS}
Transaction = create_model(
    "Transaction",
    Time=(float, Field(..., ge=0, description="Seconds since the first transaction in the capture")),
    Amount=(float, Field(..., ge=0, le=1_000_000)),
    **_fields,
)


class Reason(BaseModel):
    feature: str
    shap: float | None = None
    reconstruction_error: float | None = None


class ScoreResponse(BaseModel):
    fraud_score: float
    decision: str
    threshold: float
    model_version: str
    reasons: list[Reason]


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)  # type: ignore[valid-type]


STATE: dict = {}


def _load(model_dir: Path) -> None:
    STATE["model"] = FraudModel.load(model_dir)
    ref = model_dir / "reference.parquet"
    STATE["reference"] = pd.read_parquet(ref) if ref.exists() else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load(Path(os.getenv("MODEL_DIR", "artifacts/model")))
    yield
    STATE.clear()


app = FastAPI(title="Fraud scoring API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


def _frame(txns) -> pd.DataFrame:
    return pd.DataFrame([t.model_dump() for t in txns])


def _respond(model: FraudModel, df: pd.DataFrame) -> list[ScoreResponse]:
    return [
        ScoreResponse(fraud_score=p.score, decision="review" if p.flagged else "approve",
                      threshold=model.threshold, model_version=model.version,
                      reasons=[Reason(**r) for r in p.reasons])
        for p in model.predict(df)
    ]


@app.get("/health")
def health() -> dict:
    model: FraudModel = STATE["model"]
    return {"status": "ok", "model_version": model.version, "detector": model.meta["detector"],
            "threshold": model.threshold}


@app.post("/score", response_model=ScoreResponse)
def score(txn: Transaction) -> ScoreResponse:  # type: ignore[valid-type]
    return _respond(STATE["model"], _frame([txn]))[0]


@app.post("/score/batch", response_model=list[ScoreResponse])
def score_batch(req: BatchRequest) -> list[ScoreResponse]:
    return _respond(STATE["model"], _frame(req.transactions))


@app.post("/drift")
def drift(req: BatchRequest) -> dict:
    if STATE.get("reference") is None:
        raise HTTPException(503, "No drift reference stored with this model")
    if len(req.transactions) < 100:
        raise HTTPException(422, "Send at least 100 transactions for a meaningful drift estimate")
    model: FraudModel = STATE["model"]
    df = _frame(req.transactions)
    return drift_report(STATE["reference"], df, model.scores(df), model.threshold)
