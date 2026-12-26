"""Train the credit model and generate reference artifacts."""
from __future__ import annotations

import joblib
import pandas as pd

from src.common import FEATURES, REPORTS, TARGET, build_pipeline, load_data, scores, split, write_json


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)
    model = build_pipeline()
    model.fit(X_train, y_train)
    score = model.predict_proba(X_test)[:, 1]
    pred = (score >= 0.5).astype(int)
    metrics = scores(y_test, pred, score)
    metrics["model"] = type(model.named_steps["model"]).__name__
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)
    metrics["target_distribution"] = df[TARGET].value_counts().to_dict()
    joblib.dump(model, REPORTS / "model.joblib")
    X_train.to_csv(REPORTS / "reference_train.csv", index=False)
    X_test.to_csv(REPORTS / "current_test.csv", index=False)
    pd.DataFrame({"y": y_test, "p": score, "pred": pred}).to_csv(REPORTS / "test_predictions.csv", index=False)
    write_json("train_metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
