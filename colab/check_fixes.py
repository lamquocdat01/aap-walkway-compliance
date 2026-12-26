"""Are the FIXES.csv corrections applied in the downloaded labels? (README: 51,177 boxes; labels count 51,179)."""
import csv
import glob
import os

root = "/data"
for variant in ("v1.1", "v1fix"):
    fixes = list(csv.DictReader(open(f"{root}/{variant}/FIXES.csv")))
    print(f"== {variant}")
    for f in fixes:
        stem = os.path.splitext(f["file"])[0]
        lab = glob.glob(f"{root}/{variant}/*/labels/{stem}.txt")
        lines = [ln.strip() for ln in open(lab[0]) if ln.strip()] if lab else []
        before = " ".join(f"{float(x):.6f}" if i else x for i, x in enumerate(f["before"].split()))
        has_before = any(" ".join(f"{float(x):.6f}" if i else x for i, x in enumerate(ln.split())) == before
                         for ln in lines)
        state = ("NOT APPLIED (old box still there)" if has_before else "applied") if f["action"] == "drop_box" \
            else ("NOT APPLIED" if has_before else "applied")
        print(f"  {f['file']:<24} {f['action']:<14} line {f['line']:<2} -> {state}  ({len(lines)} boxes now)")
    n = sum(sum(1 for ln in open(p) if ln.strip()) for p in glob.glob(f"{root}/{variant}/*/labels/*.txt"))
    print(f"  total boxes in labels: {n}")
