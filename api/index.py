"""FastAPI endpoints for local use and Vercel's Python runtime."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "mental_health_pipeline.joblib"


class StudentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: int = Field(ge=13, le=60)
    gender: Literal["Female", "Male", "Non-binary / Other"]
    country: str = Field(min_length=2, max_length=80)
    academic_level: Literal["High School", "Undergraduate", "Graduate"]
    most_used_platform: Literal["Instagram", "YouTube", "TikTok", "Twitter/X", "Facebook", "LinkedIn", "Snapchat"]
    purpose_of_use: Literal["Entertainment", "Education", "Networking", "News"]
    avg_daily_usage_hours: float = Field(ge=0, le=24)
    daily_unlocks: int = Field(ge=0, le=1000)
    study_hours: float = Field(ge=0, le=24)
    physical_activity_hours: float = Field(ge=0, le=24)
    sleep_hours_per_night: float = Field(ge=0, le=24)
    stress_level: Literal["Low", "Medium", "High", "Very High"]


@lru_cache(maxsize=1)
def get_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError("Model is missing. Run `python src/train.py` before starting the API.")
    return joblib.load(MODEL_PATH)


app = FastAPI(title="Student Wellbeing Score", version="1.0.0",
              description="An educational estimate from lifestyle and social media habits; not a diagnosis.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health")
def health() -> dict:
    try:
        artifact = get_artifact()
        return {"status": "healthy", "model_loaded": True, "model": artifact["model_name"]}
    except Exception:
        return {"status": "degraded", "model_loaded": False}


@app.post("/api/predict")
def predict(student: StudentInput) -> dict:
    artifact = get_artifact()
    row = pd.DataFrame([student.model_dump()], columns=artifact["features"])
    score = float(artifact["pipeline"].predict(row)[0])
    score = round(min(100.0, max(0.0, score)), 1)
    status = "Stronger wellbeing signals" if score >= 70 else "Mixed wellbeing signals" if score >= 45 else "More support may help"
    suggestions = []
    if student.sleep_hours_per_night < 7:
        suggestions.append("A steadier sleep routine may support your day-to-day wellbeing.")
    if student.avg_daily_usage_hours > 5:
        suggestions.append("Try a short screen break or a planned offline window.")
    if student.stress_level in ("High", "Very High"):
        suggestions.append("Consider talking with someone you trust or a qualified campus support professional.")
    if student.physical_activity_hours < .5:
        suggestions.append("If practical, add a little movement to your routine.")
    if not suggestions:
        suggestions.append("Keep noticing which routines help you feel balanced and rested.")
    notice = ("This estimate comes from synthetic training data and is not a clinical screening or diagnosis."
              if artifact["data_source"] == "synthetic_demo" else
              "This educational estimate is not a clinical screening or diagnosis.")
    return {"predicted_mental_health_score": score, "status": status,
            "recommendation": " ".join(suggestions), "model": artifact["model_name"], "notice": notice}


PUBLIC_DIR = ROOT / "public"


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(PUBLIC_DIR / "index.html")


# Vercel builds the static directory as a separate deployment output; local
# Uvicorn serves it directly from this FastAPI app.
if PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")
