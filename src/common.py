"""Shared data, model and metric helpers for the monitoring homework."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "credit-g.csv"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42

TARGET = "target"
NUMERIC = ["duration", "credit_amount", "installment_commitment", "residence_since", "age", "existing_credits", "num_dependents"]
CATEGORICAL = [
    "checking_status", "credit_history", "purpose", "savings_status", "employment",
    "personal_status", "other_parties", "property_magnitude", "other_payment_plans",
    "housing", "job", "own_telephone", "foreign_worker",
]
FEATURES = NUMERIC + CATEGORICAL


def load_data(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[TARGET] = (df[TARGET] == "good").astype(int)
    return df


def split(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def derive_sex(frame: pd.DataFrame) -> pd.Series:
    return frame["personal_status"].str.contains("female", case=False, na=False).map({True: "female", False: "male"})


def build_pipeline():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    try:
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1, verbose=False, random_seed=RANDOM_STATE)
    except Exception:
        model = HistGradientBoostingClassifier(max_iter=300, random_state=RANDOM_STATE)
    return Pipeline([("preprocess", pre), ("model", model)])


def scores(y_true, y_pred, y_score) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def write_json(name: str, payload) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
