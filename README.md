# Daywell | Student Wellbeing Snapshot

A small, end-to-end machine-learning demo that explores how student routines and social media habits relate to a wellbeing score. It combines a reproducible scikit-learn regression workflow, a validated FastAPI service, and a responsive browser interface.

> **Scope:** This project uses generated demonstration data unless a compatible CSV is supplied. The score is not a clinical measure, diagnosis, or substitute for professional support. Do not use it to make decisions about a real person's health.

## What you can do

- Enter 12 routine and demographic inputs, or load a sample profile.
- Request a wellbeing estimate from the trained model and receive practical, non-diagnostic reflection prompts.
- Inspect the regression workflow in a notebook and compare three models using R², MAE, and RMSE.
- Run the same API locally or deploy the application to Vercel.

## Project layout

```text
api/index.py                         FastAPI application and request validation
public/                              Responsive HTML, CSS, and browser logic
src/train.py                         Data generation, cleaning, training, evaluation
notebooks/ml_pipeline.ipynb          Exploratory analysis and model workflow
data/                                Optional source CSV; synthetic data is generated if absent
models/mental_health_pipeline.joblib Serialized preprocessing + selected estimator
models/training_report.json          Metrics and data-cleaning summary
tests/                               API and model behavior checks
vercel.json                          Vercel Python function and static-file routes
```

## Data and modeling

The expected file is `data/student_social_media_mental_health.csv`. It must contain these fields:

`age`, `gender`, `country`, `academic_level`, `most_used_platform`, `purpose_of_use`, `avg_daily_usage_hours`, `daily_unlocks`, `study_hours`, `physical_activity_hours`, `sleep_hours_per_night`, `stress_level`, and `mental_health_score`.

If the file is not present, `src/train.py` creates 5,000 synthetic rows with an explicit, seeded generator and saves a local CSV. It deliberately includes one invalid negative activity value so the cleaning rule is exercised. The pipeline removes duplicate rows, replaces negative activity hours with zero, imputes missing feature values, applies Yeo-Johnson transformation and scaling to numeric fields, ordinal-encodes stress, and one-hot encodes nominal categories. It trains linear regression, random forest, and gradient boosting models on the same 80/20 split (`random_state=42`), then saves the candidate with the highest test-set R².

The synthetic target is bounded to 0–100 and is generated from the same lifestyle inputs the model sees. Scores and metrics demonstrate the mechanics of a regression workflow; they do **not** establish clinical validity or real-world predictive performance.

For the seeded 5,000-row demo run, gradient boosting was selected with a held-out R² of 0.627, MAE of 5.94 points, and RMSE of 7.42 points. These are synthetic-data pipeline checks only.

## Run locally

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python src/train.py
uvicorn api.index:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the interface and [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive API reference.

The API also exposes:

- `GET /api/health` — service and model status
- `POST /api/predict` — validated profile input and score response

Example request:

```json
{
  "age": 21,
  "gender": "Female",
  "country": "India",
  "academic_level": "Undergraduate",
  "most_used_platform": "YouTube",
  "purpose_of_use": "Education",
  "avg_daily_usage_hours": 3.2,
  "daily_unlocks": 72,
  "study_hours": 5.5,
  "physical_activity_hours": 1.2,
  "sleep_hours_per_night": 7.7,
  "stress_level": "Low"
}
```

## Check the project

```bash
pytest -q
```

The checks cover the synthetic-data shape and cleaning behavior, model export, health response, valid predictions, and rejected out-of-range inputs.

## Deploy

### GitHub

Create an empty repository under your GitHub account, then from this project directory:

```bash
git init -b main
git add .
git commit -m "Build student wellbeing score predictor"
git remote add origin https://github.com/<your-account>/student-mental-health-predictor.git
git push -u origin main
```

The generated model artifact is committed because the API needs it at runtime. The generated CSV is ignored; the deterministic generator can recreate it.

### Vercel

With the Vercel CLI installed and authenticated, run this from the project root:

```bash
vercel
vercel --prod
```

The included configuration routes `/api/*` to the FastAPI function and serves the browser assets from `public/`. The Vercel deployment includes the saved model artifact. If you connect the GitHub repository in Vercel project settings, future pushes can also trigger deployments.

## Privacy and limitations

The application has no database and does not save submitted form values. Vercel and its hosting infrastructure may still process request metadata under their own policies. The demo generator is not a representative sample of students; the displayed score, categories, and recommendations are illustrative. For a serious wellbeing product, replace the generated data with ethically sourced and appropriately reviewed data, obtain domain-expert and privacy review, and validate the model independently before use.
