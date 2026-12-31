"""So 2 lần chạy (2 máy / 2 lần) để kiểm tra tái lập. Xem REPRODUCIBILITY.md.

Usage: python repro_compare.py A/repro.json B/repro.json [A/runs.csv B/runs.csv] [--tol 0.005]
- Phần "data" và "seeds" phải giống hệt (danh sách ảnh, dataset, seed) -> sai là FAIL.
- "weights" (sha trọng số pretrained) và "env" (phiên bản, GPU) khác -> CẢNH BÁO (giải thích được lệch số).
- runs.csv: mọi cột số mAP*/*_ap50* lệch > tol -> FAIL.
"""
import csv, json, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.005
if "--tol" in sys.argv: args.remove(str(sys.argv[sys.argv.index("--tol") + 1]))
a, b = (json.load(open(p, encoding="utf-8")) for p in args[:2])
ok = True
for sec, strict in (("data", True), ("seeds", True), ("weights", False), ("env", False)):
    da, db = a.get(sec, {}), b.get(sec, {})
    for k in sorted(set(da) | set(db)):
        if da.get(k) != db.get(k):
            print(("FAIL " if strict else "WARN ") + f"{sec}/{k}: {da.get(k)!r} != {db.get(k)!r}")
            ok &= not strict
if len(args) >= 4:
    ra, rb = ({r.get("key") or f"{r.get('arm')}_s{r.get('seed')}": r for r in csv.DictReader(open(p, encoding="utf-8"))}
              for p in args[2:4])
    for k in sorted(set(ra) & set(rb)):
        for c in ra[k]:
            if c.startswith("mAP") or "_ap50" in c:
                try: d = abs(float(ra[k][c]) - float(rb[k][c]))
                except (TypeError, ValueError): continue
                if d > tol: print(f"FAIL {k}.{c}: lệch {d:.4f} > {tol}"); ok = False
    for k in sorted(set(ra) ^ set(rb)): print(f"WARN run chỉ có ở một bên: {k}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
