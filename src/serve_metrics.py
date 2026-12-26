"""Expose the monitoring metrics to Prometheus."""
from __future__ import annotations

import json
import time

from prometheus_client import Gauge, start_http_server

from src.common import REPORTS


def load_metrics() -> dict:
    return json.loads((REPORTS / "monitoring_metrics.json").read_text(encoding="utf-8"))


def main():
    metrics = load_metrics()
    gauges = {
        "model_f1": Gauge("model_f1", "Credit model F1 score"),
        "model_recall": Gauge("model_recall", "Credit model recall"),
        "data_drifted_features": Gauge("data_drifted_features", "Number of drifted features"),
        "fairness_recall_gap": Gauge("fairness_recall_gap", "Recall gap between sex groups"),
    }
    for name, gauge in gauges.items():
        gauge.set(float(metrics.get(name, 0.0)))
    print("Prometheus metrics on http://127.0.0.1:8000/metrics")
    start_http_server(8000)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
