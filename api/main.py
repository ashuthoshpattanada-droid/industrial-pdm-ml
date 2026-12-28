"""FastAPI inference service for AI4I 2020 predictive maintenance model.

Run:
    .venv/bin/uvicorn api.main:app --reload
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Ensure custom pipeline transformer module is importable before joblib.load
import features  # noqa: E402, F401

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "best_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"


class MachineInput(BaseModel):
    type: Literal["L", "M", "H"] = Field(..., description="Product quality variant")
    air_temp_k: float = Field(..., description="Air temperature [K]", examples=[298.1])
    process_temp_k: float = Field(
        ..., description="Process temperature [K]", examples=[308.6]
    )
    rotational_speed_rpm: float = Field(
        ..., gt=0, description="Rotational speed [rpm]", examples=[1551]
    )
    torque_nm: float = Field(..., ge=0, description="Torque [Nm]", examples=[42.8])
    tool_wear_min: float = Field(
        ..., ge=0, description="Tool wear [min]", examples=[0]
    )
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional decision threshold; defaults to metadata default_threshold.",
    )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Type": self.type,
                    "Air temperature [K]": self.air_temp_k,
                    "Process temperature [K]": self.process_temp_k,
                    "Rotational speed [rpm]": self.rotational_speed_rpm,
                    "Torque [Nm]": self.torque_nm,
                    "Tool wear [min]": self.tool_wear_min,
                }
            ]
        )


class PredictionResponse(BaseModel):
    failure_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: Literal[0, 1]
    label: Literal["Failure Alert", "Normal"]
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    model_name: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_name: str
    default_threshold: float


def load_artifacts() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline, metadata = load_artifacts()
    app.state.pipeline = pipeline
    app.state.metadata = metadata
    app.state.model_name = str(metadata["winner"])
    app.state.default_threshold = float(metadata["default_threshold"])
    yield


app = FastAPI(
    title="Industrial Predictive Maintenance API",
    description="Predict machine failure probability from AI4I 2020 sensor telemetry.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_state(request: Request) -> tuple[Any, dict[str, Any], str, float]:
    state = request.app.state
    if not hasattr(state, "pipeline") or not hasattr(state, "metadata"):
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return state.pipeline, state.metadata, state.model_name, state.default_threshold


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    _, _, model_name, default_threshold = _get_state(request)
    return HealthResponse(
        status="ok",
        model_name=model_name,
        default_threshold=default_threshold,
    )


@app.get("/metadata")
def get_metadata(request: Request) -> dict[str, Any]:
    _, metadata, _, _ = _get_state(request)
    return metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: MachineInput, request: Request) -> PredictionResponse:
    pipeline, _, model_name, default_threshold = _get_state(request)

    threshold_used = (
        payload.threshold if payload.threshold is not None else default_threshold
    )
    input_df = payload.to_dataframe()
    proba = float(pipeline.predict_proba(input_df)[0, 1])
    pred = 1 if proba >= threshold_used else 0
    label: Literal["Failure Alert", "Normal"] = (
        "Failure Alert" if pred == 1 else "Normal"
    )

    return PredictionResponse(
        failure_probability=round(proba, 4),
        prediction=pred,
        label=label,
        threshold_used=threshold_used,
        model_name=model_name,
    )
