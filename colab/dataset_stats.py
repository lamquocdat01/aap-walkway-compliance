"""Statistics of PPE-Unified v1.1 / v1-fix from the manifests (and, on Colab, from the labels).

Answers: images and boxes per split, per source, per class; class imbalance; source shift between splits;
cross-split leakage by group / source image id. Run inside the colab-cli container (manifests from Kaggle):
    docker exec aap-colab python3 dataset_stats.py            -> dataset_meta/stats.json + printed tables
With a full copy of the dataset (labels), pass its root:  python dataset_stats.py --root <dir with v1.1/ v1fix/>
"""
import argparse
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

DS = "quocdatlam/ppe-unified-v1fix-v11"
META = Path(__file__).resolve().parent / "dataset_meta"
NAMES = ["helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "goggles", "no_goggles", "boots",
         "no_boots", "mask", "no_mask"]


def manifest(variant):
    p = META / f"manifest_{variant}.csv"
    if not p.exists() or p.stat().st_size == 0:
        env = dict(os.environ, KAGGLE_API_TOKEN=(Path(__file__).parent / ".kaggle_secrets/kaggle_api_token.txt")
                   .read_text().strip())
        tmp = META / f"_dl_{variant}"
        tmp.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", DS, "-f", f"{variant}/manifest.csv", "-p", str(tmp),
                        "--force", "-q"], check=True, env=env)
        got = next(p for p in tmp.rglob("manifest.csv*") if not p.name.endswith("kaggle-partial"))
        if got.suffix == ".zip":
            import zipfile
            zipfile.ZipFile(got).extractall(got.parent)
            got = got.parent / "manifest.csv"
        got.replace(p)
    import csv
    return list(csv.DictReader(open(p, encoding="utf-8")))


def labels(root, variant, split, file):
    lp = Path(root) / variant / split / "labels" / (Path(file).stem + ".txt")
    if not lp.exists():
        return []
    return [int(ln.split()[0]) for ln in lp.read_text().splitlines() if ln.strip()]


def stats(variant, root=None):
    rows = manifest(variant)
    cols = list(rows[0].keys())
    split_col = "split"
    src_col = next(c for c in cols if c.lower() in ("source", "src"))
    id_col = next((c for c in cols if "source_image" in c.lower() or c.lower() in ("src_id", "source_id")), None)
    box_col = next((c for c in cols if "box" in c.lower()), None)
    group_col = "group_v11" if "group_v11" in cols else None
    out = {"variant": variant, "columns": cols, "images": len(rows)}
    sp = Counter(r[split_col] for r in rows)
    out["images_per_split"] = dict(sp)
    if box_col:
        bx = defaultdict(int)
        for r in rows:
            bx[r[split_col]] += int(float(r[box_col] or 0))
        out["boxes_per_split"] = dict(bx)
        out["boxes"] = sum(bx.values())
        out["background_images_per_split"] = dict(Counter(r[split_col] for r in rows
                                                          if int(float(r[box_col] or 0)) == 0))
    # source mix per split (covariate shift between splits)
    mix = defaultdict(Counter)
    for r in rows:
        mix[r[split_col]][r[src_col]] += 1
    out["source_share_per_split"] = {s: {k: round(v / sum(c.values()), 4) for k, v in sorted(c.items())}
                                     for s, c in mix.items()}
    out["source_images_per_split"] = {s: dict(sorted(c.items())) for s, c in mix.items()}
    # leakage: keys present in more than one split
    for name, col in (("group_v11", group_col), ("source_image_id", id_col)):
        if not col:
            continue
        where = defaultdict(set)
        for r in rows:
            where[r[col]].add(r[split_col])
        out[f"cross_split_{name}"] = sum(1 for s in where.values() if len(s) > 1)
        out[f"n_{name}"] = len(where)
    if group_col:
        g = Counter(r[group_col] for r in rows)
        out["group_sizes"] = {"groups": len(g), "singletons": sum(1 for v in g.values() if v == 1),
                              "largest": max(g.values())}
    # class distribution (needs labels)
    if root:
        cls = defaultdict(Counter)
        for r in rows:
            for c in labels(root, variant, r[split_col], r["file"]):
                cls[r[split_col]][NAMES[c]] += 1
        out["boxes_per_class_per_split"] = {s: {n: c.get(n, 0) for n in NAMES} for s, c in cls.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="folder that contains v1.1/ and v1fix/ (labels) for per-class counts")
    a = ap.parse_args()
    META.mkdir(exist_ok=True)
    res = {v: stats(v, a.root) for v in ("v1.1", "v1fix")}
    (META / "stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for v, s in res.items():
        print(f"== {v}: {s['images']} images, {s.get('boxes')} boxes; columns {s['columns']}")
        for k in ("images_per_split", "boxes_per_split", "background_images_per_split", "group_sizes",
                  "cross_split_group_v11", "cross_split_source_image_id", "n_source_image_id"):
            if k in s:
                print(f"  {k}: {s[k]}")
        print("  source share per split:")
        for sp_, d in sorted(s["source_share_per_split"].items()):
            print(f"    {sp_}: {d}")
        if "boxes_per_class_per_split" in s:
            print("  boxes per class per split:")
            for sp_, d in sorted(s["boxes_per_class_per_split"].items()):
                print(f"    {sp_}: {d}")


if __name__ == "__main__":
    main()
