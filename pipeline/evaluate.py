"""Evaluate calibrated parameters on the held-out test split and log to MLflow.

Usage: python -m pipeline.evaluate --test data/scenarios/test.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow

from .common import evaluate, load_scenarios


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/scenarios/test.jsonl")
    ap.add_argument("--params", default="models/walkway_params.json")
    ap.add_argument("--report", default="reports/evaluation.json")
    ap.add_argument("--experiment", default="walkway-evaluation")
    args = ap.parse_args()

    params = json.loads(Path(args.params).read_text(encoding="utf-8"))
    rows = load_scenarios(args.test)
    res = evaluate(rows, params["margin_ratio"], params["min_confidence"])
    report = {
        "margin_ratio": params["margin_ratio"],
        "min_confidence": params["min_confidence"],
        "n_test": len(rows),
        **res,
    }
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="test-split"):
        mlflow.log_params(
            {
                "margin_ratio": params["margin_ratio"],
                "min_confidence": params["min_confidence"],
                "n_test": len(rows),
            }
        )
        mlflow.log_metrics({f"test_{k}": v for k, v in res["overall"].items()})
        for bucket, m in res["by_distance"].items():
            mlflow.log_metrics({f"test_{bucket}_{k}": v for k, v in m.items()})
        mlflow.log_metric("test_recall_gap", res["recall_gap"])
        mlflow.log_artifact(str(out))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
