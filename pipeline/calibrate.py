"""Calibrate the checker's thresholds on the training split (the "training" step).

The walkway decision is a geometric rule, so there are no weights to fit. What
is learned from data is the operating point: ``margin_ratio`` and
``min_confidence``. This script grid-searches them on the train split, logs
every run to MLflow and writes the best parameters to ``models/walkway_params.json``.

Usage: python -m pipeline.calibrate --train data/scenarios/train.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import mlflow

from .common import evaluate, load_scenarios

MARGINS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20)
CONFS = (0.25, 0.35, 0.50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/scenarios/train.jsonl")
    ap.add_argument("--out", default="models/walkway_params.json")
    ap.add_argument("--min-precision", type=float, default=0.99)
    ap.add_argument("--experiment", default="walkway-calibration")
    args = ap.parse_args()

    rows = load_scenarios(args.train)
    mlflow.set_experiment(args.experiment)
    best = None
    with mlflow.start_run(run_name="grid-search"):
        mlflow.log_params({"train_file": args.train, "n_train": len(rows), "min_precision": args.min_precision})
        for margin, conf in itertools.product(MARGINS, CONFS):
            with mlflow.start_run(run_name=f"m{margin}-c{conf}", nested=True):
                res = evaluate(rows, margin, conf)
                mlflow.log_params({"margin_ratio": margin, "min_confidence": conf})
                mlflow.log_metrics({f"train_{k}": v for k, v in res["overall"].items()})
                mlflow.log_metric("train_recall_gap", res["recall_gap"])
            ok = res["overall"]["precision"] >= args.min_precision
            # selection rule: highest recall among settings that meet the precision floor
            key = (ok, res["overall"]["recall"] if ok else res["overall"]["f1"])
            if best is None or key > best[0]:
                best = (key, margin, conf, res)
        _, margin, conf, res = best
        params = {"margin_ratio": margin, "min_confidence": conf, "train_metrics": res}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(params, indent=2), encoding="utf-8")
        mlflow.log_params({"best_margin_ratio": margin, "best_min_confidence": conf})
        mlflow.log_metrics({f"best_train_{k}": v for k, v in res["overall"].items()})
        mlflow.log_artifact(str(out))
    print(json.dumps(params, indent=2))


if __name__ == "__main__":
    main()
