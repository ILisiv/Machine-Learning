from contextlib import asynccontextmanager
import json
import time
from typing import Any
from fastapi import FastAPI, HTTPException
import numpy as np
from pydantic import BaseModel

try:
    from lab09.src.model_utils import (
        LOGS_DIR,
        compute_input_hash,
        load_model,
        preprocess_and_validate,
    )
except ImportError:
    from model_utils import (
        LOGS_DIR,
        compute_input_hash,
        load_model,
        preprocess_and_validate,
    )

LOG_FILE = LOGS_DIR / "requests.jsonl"


class PredictRequest(BaseModel):
    image: Any


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    probabilities: list[float]
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(title="Lab 10 Inference Service", lifespan=lifespan)


def log_request(entry: dict[str, Any]) -> None:
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


@app.get("/health")
def health() -> dict[str, str]:
    model_loaded = getattr(app.state, "model", None) is not None
    return {"status": "ok" if model_loaded else "error"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    try:
        img = preprocess_and_validate(payload.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    batch = img[np.newaxis, :, :]
    probs = app.state.model.predict_proba(batch)[0]
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])
    latency_ms = (time.perf_counter() - start) * 1000.0

    log_request(
        {
            "timestamp": time.time(),
            "input_hash": compute_input_hash(img),
            "prediction": pred_class,
            "confidence": confidence,
            "latency_ms": round(latency_ms, 3),
        }
    )

    return PredictResponse(
        prediction=pred_class,
        confidence=confidence,
        probabilities=[float(p) for p in probs],
        latency_ms=round(latency_ms, 3),
    )