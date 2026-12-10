"""Train and serve the tutorial transaction review model."""

from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_DIR = Path(
    os.environ.get("TRANSACTION_REVIEW_DATASET", "/mnt/data/AML")
)
DATA_PATH = DATASET_DIR / "transactions.csv"
MODEL_PATH = Path(__file__).with_name("transaction-review-model.pkl")
TRAINED_MODEL_PATH = (
    Path(os.environ.get("DOMINO_ARTIFACTS_DIR", MODEL_PATH.parent)) / MODEL_PATH.name
)
NUMERIC_FEATURES = [
    "amount",
    "counterparty_age_days",
    "recent_transaction_count",
    "recent_aggregate_amount",
]
FEATURES = [*NUMERIC_FEATURES, "channel"]


@lru_cache(maxsize=1)
def load_model():
    """Load the fitted model once per endpoint process."""
    with MODEL_PATH.open("rb") as stream:
        return pickle.load(stream)


def train() -> None:
    transactions = pd.read_csv(DATA_PATH)
    train_data, evaluation_data = train_test_split(
        transactions,
        test_size=0.25,
        random_state=6480,
        stratify=transactions["needs_review"],
    )
    preprocessing = ColumnTransformer(
        [
            ("numbers", StandardScaler(), NUMERIC_FEATURES),
            ("channel", OneHotEncoder(handle_unknown="ignore"), ["channel"]),
        ]
    )
    model = make_pipeline(
        preprocessing,
        LogisticRegression(max_iter=1_000, random_state=6480),
    )
    model.fit(train_data[FEATURES], train_data["needs_review"])
    scores = model.predict_proba(evaluation_data[FEATURES])[:, 1]
    roc_auc = float(roc_auc_score(evaluation_data["needs_review"], scores))

    TRAINED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRAINED_MODEL_PATH.open("wb") as stream:
        pickle.dump(model, stream)
    print(f"Saved {TRAINED_MODEL_PATH} with evaluation ROC AUC {roc_auc:.3f}")

    project_id = os.environ.get("DOMINO_PROJECT_ID", "local")
    try:
        mlflow.set_experiment(f"synthetic-transaction-review-{project_id}")
        with mlflow.start_run(run_name="train-transaction-review-model"):
            mlflow.log_param("seed", 6480)
            mlflow.log_param("training_records", len(train_data))
            mlflow.log_metric("roc_auc", roc_auc)
            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=train_data[FEATURES].head(3),
            )
    except mlflow.exceptions.MlflowException as error:
        print(f"MLflow logging skipped: {error}")


def score_transaction(
    transaction_id: str,
    amount: float,
    counterparty_age_days: int,
    recent_transaction_count: int,
    recent_aggregate_amount: float,
    channel: str,
) -> dict:
    model = load_model()
    record = pd.DataFrame(
        [
            {
                "amount": amount,
                "counterparty_age_days": counterparty_age_days,
                "recent_transaction_count": recent_transaction_count,
                "recent_aggregate_amount": recent_aggregate_amount,
                "channel": channel,
            }
        ]
    )
    risk_score = float(model.predict_proba(record[FEATURES])[0, 1])
    priority = "high" if risk_score >= 0.65 else "medium" if risk_score >= 0.35 else "low"
    indicators = []
    if amount >= 25_000:
        indicators.append("amount is at least 25,000")
    if counterparty_age_days < 45:
        indicators.append("counterparty age is less than 45 days")
    if recent_transaction_count >= 8:
        indicators.append("recent transaction count is at least 8")
    if not indicators:
        indicators.append("no tutorial indicators crossed their review levels")
    return {
        "transaction_id": transaction_id,
        "risk_score": round(risk_score, 4),
        "review_priority": priority,
        "review_indicators": indicators,
    }


if __name__ == "__main__":
    train()
