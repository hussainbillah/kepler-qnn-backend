"""
Kepler Q-Max QNN Inference API
FastAPI service exposing the trained QNN (25 qubits, 9 layers) over HTTP.
Backends: pennylane (default), pytorch, qiskit.
"""
import os
from typing import List, Optional, Literal

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from trained_model_pennylane import PennyLaneQNNModel
from trained_model_pytorch import load_trained_model
from trained_model_qiskit import TrainedQNNModel

API_KEY = os.environ.get("API_KEY", "")

app = FastAPI(
    title="Kepler Q-Max QNN Inference API",
    description="QNN with 9 entangling layers, 25 qubits, trained on Sonicium Quantum Lab",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pre-load models at startup
_pennylane_model = PennyLaneQNNModel()
_pytorch_model = load_trained_model()
_qiskit_model = TrainedQNNModel()


def _check_auth(authorization: Optional[str], x_api_key: Optional[str]):
    if not API_KEY:
        return  # auth disabled
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
    elif x_api_key:
        token = x_api_key.strip()
    if token != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class PredictRequest(BaseModel):
    input: List[float] = Field(
        ..., min_length=1, max_length=512,
        description="Input vector, will be padded/truncated to 25",
    )
    backend: Literal["pennylane", "pytorch", "qiskit"] = "pennylane"


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    backend: str
    expectation_values: Optional[List[float]] = None
    logits: Optional[List[float]] = None
    top_bitstring: Optional[str] = None


@app.get("/")
def root():
    return {
        "service": "Kepler Q-Max QNN Inference",
        "model": "QNN 9-layer (RY/RZ + CNOT)",
        "n_qubits": 25,
        "n_layers": 9,
        "backends": ["pennylane", "pytorch", "qiskit"],
        "endpoints": ["/predict", "/compare", "/circuit", "/health"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


def _normalize_input(x: List[float], n: int = 25) -> np.ndarray:
    arr = np.array(x, dtype=np.float64)
    if len(arr) < n:
        arr = np.pad(arr, (0, n - len(arr)))
    return arr[:n]


@app.post("/predict", response_model=PredictResponse)
def predict(
    req: PredictRequest,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    _check_auth(authorization, x_api_key)
    x = _normalize_input(req.input)

    if req.backend == "pennylane":
        r = _pennylane_model.predict(x)
        return PredictResponse(
            prediction=r["prediction"],
            confidence=r["confidence"],
            backend="pennylane",
            expectation_values=r["expectation_values"],
        )
    elif req.backend == "pytorch":
        with torch.no_grad():
            t = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
            out = _pytorch_model(t)
            probs = torch.softmax(out, dim=1)[0]
            pred = int(torch.argmax(probs).item())
            conf = float(probs[pred].item())
        return PredictResponse(
            prediction=pred, confidence=conf, backend="pytorch",
            logits=out[0].tolist(),
        )
    elif req.backend == "qiskit":
        r = _qiskit_model.predict(x)
        if "error" in r:
            raise HTTPException(status_code=500, detail=r["error"])
        return PredictResponse(
            prediction=r["prediction"],
            confidence=r["confidence"],
            backend="qiskit",
            top_bitstring=r.get("top_bitstring"),
        )


@app.post("/compare")
def compare(
    req: PredictRequest,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    _check_auth(authorization, x_api_key)
    x = _normalize_input(req.input)
    results = {}
    # pennylane
    try:
        results["pennylane"] = _pennylane_model.predict(x)
    except Exception as e:
        results["pennylane"] = {"error": str(e)}
    # pytorch
    try:
        with torch.no_grad():
            t = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
            out = _pytorch_model(t)
            probs = torch.softmax(out, dim=1)[0]
            pred = int(torch.argmax(probs).item())
            results["pytorch"] = {
                "prediction": pred,
                "confidence": float(probs[pred].item()),
                "logits": out[0].tolist(),
                "backend": "pytorch",
            }
    except Exception as e:
        results["pytorch"] = {"error": str(e)}
    # qiskit
    try:
        results["qiskit"] = _qiskit_model.predict(x)
    except Exception as e:
        results["qiskit"] = {"error": str(e)}
    return results


@app.get("/circuit")
def circuit(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    _check_auth(authorization, x_api_key)
    return {
        "n_qubits": 25,
        "n_layers": 9,
        "n_parameters": 450,
        "ansatz": "RY/RZ rotations + nearest-neighbour CNOT entanglers",
        "drawing": _pennylane_model.draw(),
    }
