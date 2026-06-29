"""
FastAPI service for the Freelancer Reward Prediction model.

Loads the trained SVC model + StandardScaler exported from the notebook
and exposes a /predict endpoint. The 4 engineered features are rebuilt
here exactly the same way they were created during training, so the
caller only sends the 6 raw inputs.
"""

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Load artifacts (same folder as this file) ──────────────────────────
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "reward_model.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")

# Exact feature order the scaler/model were fitted on.
FEATURE_ORDER = [
    "experience_years",
    "availability",
    "previous_rating",
    "events_attended",
    "event_completion_rate",
    "reward_points",
    "completed_events",   # engineered
    "points_per_event",   # engineered
    "high_availability",  # engineered
    "exp_rating",         # engineered
]

app = FastAPI(
    title="Freelancer Reward Prediction API",
    description="Predicts whether a freelancer should receive a reward (0/1).",
    version="1.0.0",
)

# Allow the Streamlit frontend (different origin) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class FreelancerInput(BaseModel):
    """The 6 raw inputs a user fills in on the frontend."""

    experience_years: float = Field(..., ge=0, le=50, example=7.0)
    availability: float = Field(..., ge=0, le=1, example=0.57)
    previous_rating: float = Field(..., ge=0, le=5, example=3.59)
    events_attended: float = Field(..., ge=0, le=200, example=15.0)
    event_completion_rate: float = Field(..., ge=0, le=1, example=0.68)
    reward_points: float = Field(..., ge=0, le=100000, example=413.0)


class PredictionOutput(BaseModel):
    prediction: int
    label: str
    probability_rewarded: float
    probability_not_rewarded: float


def build_feature_vector(data: FreelancerInput) -> pd.DataFrame:
    """Recreate the 10-feature row exactly as the notebook did."""
    completed_events = data.events_attended * data.event_completion_rate
    points_per_event = data.reward_points / (data.events_attended + 1)
    high_availability = 1 if data.availability >= 0.7 else 0
    exp_rating = data.experience_years * data.previous_rating

    values = {
        "experience_years": data.experience_years,
        "availability": data.availability,
        "previous_rating": data.previous_rating,
        "events_attended": data.events_attended,
        "event_completion_rate": data.event_completion_rate,
        "reward_points": data.reward_points,
        "completed_events": completed_events,
        "points_per_event": points_per_event,
        "high_availability": high_availability,
        "exp_rating": exp_rating,
    }
    # DataFrame with the exact column names/order the scaler was fitted on.
    return pd.DataFrame([[values[name] for name in FEATURE_ORDER]], columns=FEATURE_ORDER)


@app.get("/")
def root():
    return {"status": "ok", "message": "Freelancer Reward Prediction API. See /docs"}


@app.get("/health")
def health():
    return {"status": "healthy", "model": type(model).__name__}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: FreelancerInput):
    X = build_feature_vector(data)
    X_scaled = scaler.transform(X)

    pred = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0]  # [p(class0), p(class1)]

    return PredictionOutput(
        prediction=pred,
        label="Rewarded" if pred == 1 else "Not Rewarded",
        probability_rewarded=round(float(proba[1]), 4),
        probability_not_rewarded=round(float(proba[0]), 4),
    )
