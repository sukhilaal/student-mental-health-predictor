"""Train and export a reproducible student wellbeing regression pipeline."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, MODEL_DIR = ROOT / "data", ROOT / "models"
TARGET = "mental_health_score"
NUMERIC = ["age", "avg_daily_usage_hours", "daily_unlocks", "study_hours", "physical_activity_hours", "sleep_hours_per_night"]
ORDINAL = ["stress_level"]
CATEGORICAL = ["gender", "country", "academic_level", "most_used_platform", "purpose_of_use"]
FEATURES = NUMERIC + ORDINAL + CATEGORICAL
STRESS = ["Low", "Medium", "High", "Very High"]


def generate_synthetic_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate plausible demo data when the source CSV is unavailable."""
    rng = np.random.default_rng(seed)
    age = rng.integers(13, 41, n)
    gender = rng.choice(["Female", "Male", "Non-binary / Other"], n, p=[.49, .48, .03])
    country = rng.choice(["United States", "India", "United Kingdom", "Canada", "Australia", "Other"], n, p=[.28, .25, .14, .10, .08, .15])
    academic = rng.choice(["High School", "Undergraduate", "Graduate"], n, p=[.30, .52, .18])
    platform = rng.choice(["Instagram", "YouTube", "TikTok", "Twitter/X", "Facebook", "LinkedIn", "Snapchat"], n, p=[.22, .23, .20, .10, .08, .07, .10])
    purpose = rng.choice(["Entertainment", "Education", "Networking", "News"], n, p=[.48, .30, .14, .08])
    usage = np.clip(rng.gamma(2.2, 1.25, n), .1, 12)
    unlocks = np.clip(rng.poisson(48 + usage * 13, n), 1, 350)
    study = np.clip(rng.normal(4.2, 1.8, n) + (academic == "Graduate") * .7, 0, 14)
    activity = np.clip(rng.gamma(1.7, .65, n), 0, 6)
    sleep = np.clip(rng.normal(7.1 - .11 * (usage - 3), 1.15, n), 2.5, 12)
    stress_score = .9 * (usage > 5) + .7 * (sleep < 6) + .45 * (study > 7) - .5 * (activity > 1.2) + rng.normal(0, .75, n)
    stress = np.select([stress_score < -.25, stress_score < .65, stress_score < 1.5], STRESS[:3], default=STRESS[3])
    stress_num = pd.Series(stress).map({k: i for i, k in enumerate(STRESS)}).to_numpy()
    score = (77 + 1.55 * (sleep - 7) + 2.2 * (activity - 1) - 2.4 * (usage - 3) - 6.2 * stress_num
             + .35 * (study - 4) - .025 * (unlocks - 80) + rng.normal(0, 7.5, n))
    df = pd.DataFrame({"age": age, "gender": gender, "country": country, "academic_level": academic,
        "most_used_platform": platform, "purpose_of_use": purpose, "avg_daily_usage_hours": usage.round(2),
        "daily_unlocks": unlocks, "study_hours": study.round(2), "physical_activity_hours": activity.round(2),
        "sleep_hours_per_night": sleep.round(2), "stress_level": stress, TARGET: np.clip(score, 0, 100).round(1)})
    df.loc[0, "physical_activity_hours"] = -0.4  # Exercise the documented data-cleaning rule.
    return df


def load_data() -> tuple[pd.DataFrame, str]:
    path = DATA_DIR / "student_social_media_mental_health.csv"
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        marker = DATA_DIR / ".synthetic_demo.sha256"
        source = "synthetic_demo" if marker.exists() and marker.read_text(encoding="utf-8").strip() == digest else "provided_csv"
        return pd.read_csv(path), source
    DATA_DIR.mkdir(exist_ok=True)
    df = generate_synthetic_data()
    df.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (DATA_DIR / ".synthetic_demo.sha256").write_text(digest, encoding="utf-8")
    return df, "synthetic_demo"


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = FEATURES + [TARGET]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    result = df[required].copy()
    before = len(result)
    result = result.drop_duplicates().copy()
    duplicates = before - len(result)
    invalid = int((result["physical_activity_hours"] < 0).sum())
    result.loc[result["physical_activity_hours"] < 0, "physical_activity_hours"] = 0.0
    result = result.dropna(subset=[TARGET])
    return result, {"rows_before": before, "duplicate_rows_removed": duplicates,
                    "negative_activity_values_fixed": invalid, "rows_after": len(result)}


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
                        ("scale", StandardScaler())])
    ordinal = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encode", OrdinalEncoder(categories=[STRESS], handle_unknown="use_encoded_value", unknown_value=-1))])
    nominal = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("numeric", numeric, NUMERIC), ("stress", ordinal, ORDINAL), ("categorical", nominal, CATEGORICAL)])


def train() -> dict:
    raw, source = load_data()
    df, cleaning = clean_data(raw)
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=.2, random_state=42)
    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=180, min_samples_leaf=2, max_features=.9, random_state=42, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=160, learning_rate=.055, max_depth=2, loss="huber", random_state=42),
    }
    results, fitted = {}, {}
    for name, estimator in candidates.items():
        model = Pipeline([("preprocessor", make_preprocessor()), ("regressor", estimator)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {"r2": float(r2_score(y_test, pred)), "mae": float(mean_absolute_error(y_test, pred)),
                         "rmse": float(np.sqrt(mean_squared_error(y_test, pred)))}
        fitted[name] = model
    winner = max(results, key=lambda name: results[name]["r2"])
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": fitted[winner], "features": FEATURES, "target": TARGET,
                 "score_min": 0.0, "score_max": 100.0, "model_name": winner,
                 "data_source": source, "training_rows": len(df)}, MODEL_DIR / "mental_health_pipeline.joblib", compress=3)
    report = {"data_source": source, "n_rows": len(df), "cleaning": cleaning, "selected_model": winner,
              "metrics": results, "target_scale": "0-100 synthetic wellbeing score; not a clinical measure"}
    (MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    train()
