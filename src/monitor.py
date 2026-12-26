"""Simulate drift, detect it, and calculate fairness by sex."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.common import CATEGORICAL, FEATURES, NUMERIC, REPORTS, TARGET, derive_sex, load_data, scores, split, write_json


def psi_numeric(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()
    if reference.empty or current.empty:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    ref = reference.astype(str).value_counts(normalize=True)
    cur = current.astype(str).value_counts(normalize=True)
    keys = sorted(set(ref.index) | set(cur.index))
    rp = np.clip(ref.reindex(keys, fill_value=0).to_numpy(), 1e-6, None)
    cp = np.clip(cur.reindex(keys, fill_value=0).to_numpy(), 1e-6, None)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def simulate_drift(X: pd.DataFrame, y: pd.Series):
    """Shift age +5 and resample to a 50/50 class distribution."""
    X_out = X.copy()
    X_out["age"] = pd.to_numeric(X_out["age"]) + 5
    # Balance target classes in the simulated batch.
    rng = np.random.default_rng(42)
    pools = [y[y == label].index.to_numpy() for label in (0, 1)]
    n_per_class = min(len(pool) for pool in pools)
    idx = []
    for pool in pools:
        idx.extend(rng.choice(pool, size=n_per_class, replace=True))
    idx = np.asarray(idx)
    return X_out.loc[idx].reset_index(drop=True), pd.Series(y.loc[idx].to_numpy(), name=TARGET)


def drift_report(X_reference: pd.DataFrame, X_current: pd.DataFrame) -> dict:
    features = {}
    for col in FEATURES:
        if col in NUMERIC:
            psi = psi_numeric(X_reference[col], X_current[col])
            stat = ks_2samp(pd.to_numeric(X_reference[col], errors="coerce").dropna(), pd.to_numeric(X_current[col], errors="coerce").dropna()).pvalue
            features[col] = {"psi": float(psi), "ks_pvalue": float(stat), "drift": bool(psi >= 0.2 or stat < 0.05)}
        else:
            psi = psi_categorical(X_reference[col], X_current[col])
            features[col] = {"psi": float(psi), "ks_pvalue": None, "drift": bool(psi >= 0.2)}
    return {
        "summary": {"n_features": len(features), "n_drifted": int(sum(bool(v["drift"]) for v in features.values()))},
        "features": features,
    }


def evidently_report(X_reference: pd.DataFrame, X_current: pd.DataFrame) -> str | None:
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=X_reference, current_data=X_current)
        path = REPORTS / "evidently_drift_report.html"
        report.save_html(str(path))
        return str(path.name)
    except Exception:
        return None


def fairness_report(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    sex = derive_sex(X)
    groups = {}
    for value in sorted(sex.unique()):
        mask = sex == value
        m = scores(y[mask], pred[mask], proba[mask])
        m["selection_rate"] = float(pd.Series(pred[mask]).mean())
        groups[value] = m
    recalls = [g["recall"] for g in groups.values()]
    return {"sex_groups": groups, "recall_gap": float(max(recalls) - min(recalls))}


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)
    model = joblib.load(REPORTS / "model.joblib")
    X_drift, y_drift = simulate_drift(X_test, y_test)
    X_drift.to_csv(REPORTS / "drifted_test.csv", index=False)
    y_drift.to_csv(REPORTS / "drifted_target.csv", index=False)
    report = drift_report(X_train, X_drift)
    report["age_shift"] = 5
    report["target_distribution"] = {
        "reference": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "drifted": {str(k): int(v) for k, v in y_drift.value_counts().items()},
    }
    report["evidently_html"] = evidently_report(X_train, X_drift)
    write_json("drift_report.json", report)
    fair = fairness_report(model, X_test, y_test)
    fair["drifted"] = fairness_report(model, X_drift, y_drift)
    write_json("fairness_report.json", fair)
    score = model.predict_proba(X_test)[:, 1]
    pred = (score >= 0.5).astype(int)
    metrics = scores(y_test, pred, score)
    metrics.update({"drift_n_drifted": report["summary"]["n_drifted"], "fairness_recall_gap": fair["recall_gap"]})
    write_json("monitoring_metrics.json", metrics)

    # Prometheus text exposition file
    lines = [
        "# HELP model_f1 F1 score of the credit model", "# TYPE model_f1 gauge",
        f"model_f1 {metrics['f1']:.6f}",
        "# HELP model_recall Recall of the credit model", "# TYPE model_recall gauge",
        f"model_recall {metrics['recall']:.6f}",
        "# HELP data_drifted_features Number of features detected as drifted", "# TYPE data_drifted_features gauge",
        f"data_drifted_features {report['summary']['n_drifted']}",
        "# HELP fairness_recall_gap Recall gap between sex groups", "# TYPE fairness_recall_gap gauge",
        f"fairness_recall_gap {fair['recall_gap']:.6f}",
    ]
    (REPORTS / "prometheus_metrics.prom").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Simple plots
    pd.DataFrame({k: v["psi"] for k, v in report["features"].items()}, index=["psi"]).T.sort_values("psi").plot.barh(figsize=(7, 4), color="#2563eb")
    plt.axvline(0.2, color="red", linestyle="--")
    plt.title("PSI by feature (threshold 0.2)")
    plt.tight_layout()
    plt.savefig(REPORTS / "psi.png", dpi=160)
    plt.close()
    labels = list(fair["sex_groups"])
    pd.DataFrame({label: fair["sex_groups"][label] for label in labels}, index=["precision", "recall", "f1"]).T.plot.bar(figsize=(6, 4))
    plt.title("Fairness by sex")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(REPORTS / "fairness.png", dpi=160)
    plt.close()
    print(json.dumps({"metrics": metrics, "drift": report["summary"], "fairness": fair}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
