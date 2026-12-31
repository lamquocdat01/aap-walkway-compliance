"""Paired bootstrap for the 2-class (helmet / no_helmet) experiment: python colab/helmet_2cls_ci.py [n_boot]

Reuses the label reader, matcher and AP of data_audit.py (test split only) and compares the mean AP50 of the two helmet
classes on the v1.1 test set. Every model sees the same image resamples; one process per model. Writes
results/compare/helmet_2cls_ci.json. Needs the local (git-ignored) *_test_preds.json files.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TAGS = ["h1_yolo26s_f0", "h3_yolo26s_2cls", "h2_rfdetr-s", "h3_rfdetr-s_2cls"]
PAIRS = [(1, 0), (3, 2), (3, 1), (2, 0)]
COLS = ("helmet", "no_helmet", "mean")


def audit_defs():
    """data_audit.py without its train/val label counts (section A loop and section B)."""
    src = (HERE / "data_audit.py").read_text(encoding="utf-8")
    head, rest = src.split("\nout = {}\n", 1)
    body = rest.split("# ---------------- C: own AP50 + bootstrap ----------------", 1)[1].split("\ncls_ref = ")[0]
    ns = {"__file__": str(HERE / "data_audit.py"), "__name__": "data_audit_defs"}
    exec(compile(head + '\nG = {"test": split_gt("test")[:2]}\n' + body, "data_audit.py", "exec"), ns)
    return ns


def run(tag, n_boot):
    sys.argv = sys.argv[:1]
    ns = audit_defs()
    n = ns["NI"]
    dets = json.loads((RES / tag / f"{tag}_v1.1_s0_test_preds.json").read_text(encoding="utf-8"))
    m = ns["match"]([d for d in dets if d["category_id"] in (0, 1)])
    w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, size=n_boot).astype(float)

    def score(weights):
        mean, aps = ns["mAP"](m, weights, classes=(0, 1))
        return [*aps, mean]
    return np.array(score(np.ones(n))), np.array([score(x) for x in w])


def ci(x):
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]


if __name__ == "__main__":
    n_boot = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    with ProcessPoolExecutor(len(TAGS)) as ex:
        r = list(ex.map(run, TAGS, [n_boot] * len(TAGS)))
    out = {"n_boot": n_boot, "models": {}, "paired_diff": {}}
    for tag, (p, b) in zip(TAGS, r, strict=True):
        ref = next(iter(json.loads((RES / tag / "state.json").read_text(encoding="utf-8")).values()))
        ref = ref["coco_ap50_test_per_class"]
        out["models"][tag] = {**{c: round(float(p[i]), 4) for i, c in enumerate(COLS)},
                              "pycocotools": [ref["helmet"], ref["no_helmet"]], "CI95_mean": ci(b[:, 2])}
    for i, j in PAIRS:
        d, p = r[i][1] - r[j][1], r[i][0] - r[j][0]
        out["paired_diff"][f"{TAGS[i]} - {TAGS[j]}"] = {
            c: {"diff": round(float(p[k]), 4), "CI95": ci(d[:, k])} for k, c in enumerate(COLS)}
    (RES / "compare" / "helmet_2cls_ci.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
