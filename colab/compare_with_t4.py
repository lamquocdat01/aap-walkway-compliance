"""Compare Colab re-runs (colab/results/<tag>/state.json) with the original T4 runs (ppe/benchmark/results/t4/).

Both sides use the same evaluator (Ultralytics model.val, conf 0.001) on the same PPE-Unified split, so the numbers
are directly comparable. Rows: one per (source, model, variant), mean ± std over seeds; per-class AP@50 on test.

Usage:
  python colab/compare_with_t4.py                       # every colab/results/*/state.json
  python colab/compare_with_t4.py --tags c1_yolo26s c2_rtdetr-x --out colab/results/compare
"""
import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
T4 = HERE.parent / "ppe" / "benchmark" / "results" / "t4"
METRICS = ("mAP50_val", "mAP50_test", "mAP50_95_test", "P_test", "R_test", "train_min",
           "coco_AP50_test", "coco_AP50_95_test", "latency_ms_b1", "trainable_frac", "params_M")
BASELINES = HERE / "documented_baselines.json"


def load_runs(path, source):
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = []
    for key, r in state.items():
        if r.get("quick_test"):
            continue  # smoke tests are not results
        if (r.get("hp") or {}).get("classes"):
            continue  # class-subset runs: their mAP averages other classes, not comparable with the 12-class table
        rows.append({"source": source, "key": key, **r})
    return rows


def aggregate(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["source"], r["model"], r.get("freeze", 0), r["variant"]), []).append(r)
    out = []
    for (source, model, freeze, variant), rs in sorted(groups.items()):
        row = {"source": source, "model": model, "variant": variant, "n_seeds": len(rs), "freeze": freeze,
               "seeds": ",".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"]))}
        for m in METRICS:
            vals = [r[m] for r in rs if r.get(m) is not None]
            row[m] = round(statistics.mean(vals), 4) if vals else None
            row[f"{m}_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else None
        row["train_min_partial"] = any(r.get("train_min_partial") for r in rs)
        classes = sorted({c for r in rs for c in r.get("ap50_test_per_class", {})})
        row["per_class"] = {c: round(statistics.mean(r["ap50_test_per_class"][c] for r in rs
                                                     if c in r.get("ap50_test_per_class", {})), 4) for c in classes}
        cc = sorted({c for r in rs for c in r.get("coco_ap50_test_per_class", {})})
        row["coco_per_class"] = {}
        for c in cc:
            vals = [r["coco_ap50_test_per_class"][c] for r in rs
                    if r.get("coco_ap50_test_per_class", {}).get(c) is not None]
            row["coco_per_class"][c] = round(statistics.mean(vals), 4) if vals else None
        out.append(row)
    return out


def fmt(v, s=None):
    if v is None:
        return "—"
    return f"{v:.4f}" + (f" ± {s:.4f}" if s is not None else "")


def markdown(agg):
    lines = ["| Source | Model | Freeze | Variant | Seeds | mAP50 val | mAP50 test | mAP50-95 test | P | R | "
             "Train min |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in agg:
        lines.append(f"| {r['source']} | {r['model']} | {r['freeze']} | {r['variant']} | {r['seeds']} | "
                     f"{fmt(r['mAP50_val'])} | "
                     f"{fmt(r['mAP50_test'], r['mAP50_test_std'])} | {fmt(r['mAP50_95_test'], r['mAP50_95_test_std'])}"
                     f" | {fmt(r['P_test'])} | {fmt(r['R_test'])} | {train_min_cell(r)} |")
    classes = sorted({c for r in agg for c in r["per_class"]})
    if classes:
        lines += ["", "Test AP@50 per class (mean over seeds)", "",
                  "| Source | Model | Variant | " + " | ".join(classes) + " |",
                  "|---|---|---|" + "---|" * len(classes)]
        for r in agg:
            lines.append(f"| {r['source']} | {r['model']} | {r['variant']} | "
                         + " | ".join(fmt(r["per_class"].get(c)) for c in classes) + " |")
    return "\n".join(lines) + "\n"


ARCH = {"yolo26s": ("CNN", "YOLO26s"), "rtdetr-l": ("Transformer", "RT-DETR-L"),
        "rfdetr-s": ("Transformer", "RF-DETR-S")}


def train_min_cell(r):
    if not r["train_min"]:
        return "—"
    return f"≥{r['train_min']}*" if r.get("train_min_partial") else f"{r['train_min']}"


def merged_table(agg, variant="v1.1"):
    """The merged table: Colab rows only (all scored with pycocotools on the same test split), baseline first."""
    rows = [r for r in agg if r["source"].startswith("colab:") and r["variant"] == variant
            and r.get("coco_AP50_test") is not None]
    rows.sort(key=lambda r: (r["model"] != "yolo26s", r["model"], r["freeze"]))
    lines = [f"Merged table — PPE-Unified {variant} test, every row scored with pycocotools (maxDets 300)", "",
             "| Direction | Model | Architecture | Freeze | Trainable | mAP50 | mAP50-95 | AP50 no_helmet | "
             "Latency b1 (ms) | Train (min) | Seeds |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        arch, name = ARCH.get(r["model"], ("?", r["model"]))
        direction = "Baseline" if r["model"] == "yolo26s" and not r["freeze"] else (
            "1 (freeze)" if r["model"] == "yolo26s" else "2 (transformer)")
        tr = "—" if r.get("trainable_frac") is None else f"{r['trainable_frac'] * 100:.0f}%"
        nh = r.get("coco_per_class", {}).get("no_helmet")
        lines.append(f"| {direction} | {name} | {arch} | {r['freeze']} | {tr} | "
                     f"{fmt(r['coco_AP50_test'], r['coco_AP50_test_std'])} | "
                     f"{fmt(r['coco_AP50_95_test'], r['coco_AP50_95_test_std'])} | {fmt(nh)} | "
                     f"{r['latency_ms_b1'] or '—'} | {train_min_cell(r)} | {r['seeds']} |")
    if any(r.get("train_min_partial") for r in rows):
        lines += ["", "\\* last Colab session only: the run was resumed across sessions and RF-DETR logs no per-epoch "
                      "wall time, so this is a lower bound, not the full training cost."]
    return "\n".join(lines) + "\n"


def reproduction_table(agg, baselines=BASELINES, variant="v1.1"):
    """Colab re-runs (freeze 0) against the numbers documented by the earlier runs, each with ITS evaluator."""
    doc = json.loads(Path(baselines).read_text(encoding="utf-8"))
    lines = ["Reproduction check — Colab re-run vs documented value (same evaluator on both sides)", "",
             "| Model | Evaluator | Documented mAP50 | Colab mAP50 | Δ | Tolerance | Reproduced |",
             "|---|---|---|---|---|---|---|"]
    for model in ("yolo26s", "rtdetr-l", "rfdetr-s"):
        d = doc.get(model)
        runs = [r for r in agg if r["source"].startswith("colab:") and r["model"] == model and not r["freeze"]
                and r["variant"] == variant]
        if not d or not runs:
            continue
        key = "coco_AP50_test" if d["evaluator"].startswith("pycocotools") else "mAP50_test"
        ref = d.get(key)
        got = runs[0].get(key)
        if ref is None or got is None:
            continue
        tol = max(2 * (d.get("seed_std_mAP50_test") or 0), 0.01)
        delta = got - ref
        lines.append(f"| {ARCH[model][1]} | {d['evaluator'].split(' ')[0]} | {ref:.4f} | {got:.4f} | {delta:+.4f} | "
                     f"±{tol:.4f} | {'yes' if abs(delta) <= tol else 'NO'} |")
    return "\n".join(lines) + "\n"


def total_train_min(results_csv):
    """Train minutes summed over ALL Colab sessions of a resumed Ultralytics run.

    state.json's train_min only times the last session. results.csv's cumulative 'time' column (seconds) restarts
    at every resume, so the total is the sum of the last value of each segment. None if unavailable.
    """
    import csv
    try:
        with open(results_csv, newline="", encoding="utf-8") as f:
            times = [float(r["time"]) for r in csv.DictReader(f, skipinitialspace=True) if r.get("time")]
    except (OSError, KeyError, ValueError):
        return None
    if not times:
        return None
    total = sum(a for a, b in zip(times, times[1:], strict=False) if b < a) + times[-1]
    return round(total / 60, 1)


def collect(tags=None, results=HERE / "results", t4=T4):
    rows = []
    for p in sorted(Path(t4).glob("*/state.json")):
        rows += load_runs(p, "t4 (Kaggle)")
    dirs = [Path(results) / t for t in tags] if tags else sorted(Path(results).glob("*"))
    for d in dirs:
        if (d / "state.json").exists():
            runs = load_runs(d / "state.json", f"colab:{d.name}")
            for r in runs:
                tm = total_train_min(d / f"{r['key']}_results.csv")
                if tm is not None and tm > (r.get("train_min") or 0):
                    r["train_min"] = tm                 # resumed run: all sessions, not only the last one
                elif tm is None and r.get("family") == "rfdetr" and r.get("train_min"):
                    # RF-DETR logs no wall time per epoch, so a run resumed across Colab sessions only has the
                    # time of its last session: report it as a lower bound, not as the training cost
                    r["train_min_partial"] = True
            rows += runs
        elif tags:
            print(f"WARNING: {d / 'state.json'} not found")
    return aggregate(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tags", nargs="*", help="result folders under colab/results (default: all)")
    ap.add_argument("--out", help="folder for compare.md and compare.json")
    a = ap.parse_args(argv)
    agg = collect(a.tags)
    md = merged_table(agg) + "\n" + reproduction_table(agg) + "\nAll runs (each with its own evaluator)\n\n" \
        + markdown(agg)
    print(md)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "compare.md").write_text(md, encoding="utf-8")
        (out / "compare.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")
        print("written", out / "compare.md", out / "compare.json")


if __name__ == "__main__":
    main()
