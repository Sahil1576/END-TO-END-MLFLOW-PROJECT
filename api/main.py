import os
import sys
import json
import base64
import shutil
import threading
import importlib
from pathlib import Path
from datetime import datetime

# ---- Project root par set karo, jethi uvicorn kyathi pan chalavo config path barabar male ----
BASE_DIR = Path(__file__).resolve().parent.parent
os.chdir(BASE_DIR)
sys.path.insert(0, str(BASE_DIR))

# ---- Server ma matplotlib GUI backend nahi chale, etle Agg compulsory ----
import matplotlib
matplotlib.use("Agg")

import yaml
import pandas as pd
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.schema import PredictionRequest, PredictionResponse

# ---- Pipeline stages: import path tamara folder structure mujab badli lejo ----
from src.stages.data_ingestion import DataIngestion
from src.stages.data_validation import DataValidation
from src.stages.data_transformation import DataTransformation
from src.stages.model_training import ModelTrainer
from src.stages.model_evaluation import ModelEvaluation
from src.stages.model_register import ModelRegistry

from src.train_pipeline import PipelineRunner


app = FastAPI(title="Telecom Customer Churn API", version="1.0")

# Frontend alag port / file:// thi khole to jaruri
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

with open(BASE_DIR / "config" / "config.yaml", "r") as f:
    EVAL = yaml.safe_load(f)["model_evaluation"]

FRONTEND_DIR = BASE_DIR / "frontend"


# =====================================================
# Predictor (lazy load + train pachhi reload)
# =====================================================
_predict_module = None


def get_predictor():
    global _predict_module
    if _predict_module is None:
        _predict_module = importlib.import_module("prediction.predict")
    return _predict_module


def reload_predictor():
    """Train pachhi navu pipeline.pkl / preprocessor.pkl memory ma load karva."""
    global _predict_module
    if _predict_module is None:
        _predict_module = importlib.import_module("prediction.predict")
    else:
        importlib.reload(_predict_module)


# =====================================================
# Artifacts backup / restore
# (train fail thay ke model better na hoy to junu working model pachhu aave)
# =====================================================
ARTIFACT_DIRS = [
    BASE_DIR / "artifacts" / "transformation",
    BASE_DIR / "artifacts" / "training",
    BASE_DIR / "artifacts" / "evaluation",
]
BACKUP_DIR = BASE_DIR / "artifacts" / "_backup"


def backup_artifacts():
    if BACKUP_DIR.exists():
        shutil.rmtree(BACKUP_DIR)
    for d in ARTIFACT_DIRS:
        if d.exists():
            shutil.copytree(d, BACKUP_DIR / d.name)


def restore_artifacts():
    for d in ARTIFACT_DIRS:
        b = BACKUP_DIR / d.name
        if b.exists():
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(b, d)


_train_lock = threading.Lock()


# =====================================================
# 1) TRAIN
# =====================================================
@app.post("/train")
def train():
    """Raw CSV + SQL data combine karine puro pipeline train kare."""

    if not _train_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Training already running. Wait for it to finish.")

    steps = {}
    try:
        backup_artifacts()

        try:
            # steps["ingestion"] = DataIngestion().read_csv()
            # steps["validation"] = DataValidation().main()
            # steps["transformation"] = DataTransformation().prepare_data()
            # steps["training"] = ModelTrainer().train_model()
            # steps["evaluation"] = ModelEvaluation().evaluate_model()
            # steps["registry"] = ModelRegistry().register()

            PipelineRunner(
                DataIngestion(),
                DataValidation(),
                DataTransformation(),
                ModelTrainer(),
                ModelEvaluation(),
                ModelRegistry()
            ).run()

        except Exception as e:
            restore_artifacts()  

            if "did not improve" in str(e):
                return {
                    "status": "rejected",
                    "registered": False,
                    "message": "The new model was not better than the current one, so the current model stays active.",
                    "detail": str(e),
                    "steps": steps,
                }

            raise HTTPException(
                status_code=500,
                detail={"message": str(e), "completed_steps": list(steps)},
            )

        reload_predictor()

        return {"status": "success", "registered": True, "steps": steps}

    finally:
        _train_lock.release()


# =====================================================
# 2) PREDICT
# =====================================================
EXAMPLES = {
    "monthly_contract": {
        "summary": "Monthly contract customer",
        "value": {
            "Gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "Tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Monthly",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Manual",
            "MonthlyCharges": 85.5,
            "TotalCharges": 1026.0,
        },
    },
    "two_year_contract": {
        "summary": "Two year contract customer",
        "value": {
            "Gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "Tenure": 60,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 65.0,
            "TotalCharges": 3900.0,
        },
    },
}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest = Body(openapi_examples=EXAMPLES)):
    try:
        result = get_predictor().prediction(**req.model_dump())

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="The model is not trained yet. Run retraining first (POST /train).",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "churn": result['churn'],
        "prediction": result["prediction"],
        "probability": result["probability"],
    }


# =====================================================
# 3) MODEL HEALTH  (badhu ek j route ma)
# =====================================================
CLASS_ROW_LABELS = ["0", "1", "accuracy", "macro avg", "weighted avg"]


def _read_json(path_str: str):
    p = Path(path_str)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_classification_report(path_str: str):
    """CSV ne DataFrame jevi table (columns + rows) ma convert kare."""
    p = Path(path_str)
    if not p.exists():
        return None

    df = pd.read_csv(p)

    # junu CSV (index=False) ma class names hota nathi -> default labels
    if "class" not in df.columns:
        labels = CLASS_ROW_LABELS if len(df) == len(CLASS_ROW_LABELS) else [str(i) for i in range(len(df))]
        df.insert(0, "class", labels)
    df["class"] = df["class"].astype(str)

    # sklearn quirk: 'accuracy' row ma value badhi columns ma repeat thay che
    mask = df["class"] == "accuracy"
    if mask.any() and {"precision", "recall", "f1-score", "support"}.issubset(df.columns):
        acc = float(df.loc[mask, "f1-score"].iloc[0])
        total = df.loc[df["class"].isin(["0", "1"]), "support"].sum()
        df[["precision", "recall", "f1-score", "support"]] = df[
            ["precision", "recall", "f1-score", "support"]
        ].astype(float)
        df.loc[mask, ["precision", "recall"]] = None
        df.loc[mask, "f1-score"] = acc
        df.loc[mask, "support"] = float(total)

    return {
        "columns": list(df.columns),
        "rows": json.loads(df.to_json(orient="records")),   # NaN -> null
    }


def _image_to_base64(path_str: str):
    p = Path(path_str)
    if not p.exists():
        return None
    encoded = base64.b64encode(p.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


@app.get("/model/health")
def model_health():
    """Evaluation report + classification report + confusion matrix + feature importance, ek j response ma.

    Je file hoy e aave, je na hoy e None. Etle dashboard ma images hoy to dekhay j.
    """
    sections = {
        "evaluation_report": _read_json(EVAL["evaluation_report"]),
        "classification_report": _read_classification_report(EVAL["classification_report"]),
        "confusion_matrix_image": _image_to_base64(EVAL["confusion_metrics"]),
        "feature_importance_image": _image_to_base64(EVAL["feature_importance"]),
    }

    missing = [name for name, value in sections.items() if value is None]

    if len(missing) == len(sections):
        status = "not_trained"
    elif missing:
        status = "partial"
    else:
        status = "ready"

    report_path = Path(EVAL["evaluation_report"])
    last_evaluated_at = (
        datetime.fromtimestamp(report_path.stat().st_mtime).isoformat(timespec="seconds")
        if report_path.exists()
        else None
    )

    return {
        "status": status,
        "missing": missing,
        "last_evaluated_at": last_evaluated_at,
        **sections,
    }


# =====================================================
# Dashboard (frontend/ folder) -> http://127.0.0.1:8000/app/
# =====================================================
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/app/")


if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")