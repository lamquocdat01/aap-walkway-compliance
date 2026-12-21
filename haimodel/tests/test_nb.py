"""Chạy thử cell CONFIG/DATA/CHECK/BUILD của notebook trên dataset giả 12 lớp (không cần GPU, không cần Kaggle)."""
import json, os, sys, shutil, tempfile, ast
from pathlib import Path

nb = json.load(open(sys.argv[1], encoding="utf-8"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
# 1) mọi cell (bỏ dòng %pip) phải parse được
for i, c in enumerate(code):
    ast.parse("\n".join(l for l in c.splitlines() if not l.startswith("%")))
print("syntax ok:", len(code), "code cells")

NAMES = ["helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "goggles", "no_goggles",
         "boots", "no_boots", "mask", "no_mask"]
tmp = Path(tempfile.mkdtemp()); root = tmp / "v1.1"
spec = {  # split -> list of (stem, source, [class ids])
    "train": [("a1", "A", [0, 0, 1]), ("a2", "A", [1]), ("b1", "B", [2, 3, 0]), ("b2", "B", [9]),
              ("c1", "C", [10, 6]), ("c2", "C", [11, 7, 4, 5]), ("c3", "C", []), ("c4", "C", [0, 10])]
             + [(f"h{i}", "A", [0]) for i in range(30)],
    "val": [("v1", "A", [0, 1]), ("v2", "C", [10])],
    "test": [("t1", "A", [0, 1]), ("t2", "C", [11, 6]), ("t3", "B", [3])],
}
man = []
for sp, items in spec.items():
    (root / sp / "images").mkdir(parents=True); (root / sp / "labels").mkdir(parents=True)
    for stem, src, cls in items:
        (root / sp / "images" / f"{stem}.jpg").write_bytes(b"x")
        (root / sp / "labels" / f"{stem}.txt").write_text("".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in cls))
        man.append(f"{sp}/images/{stem}.jpg,{sp},{src},{stem},{len(cls)},g{stem}")
(root / "manifest.csv").write_text("file,split,source,source_id,n_boxes,group_v11\n" + "\n".join(man) + "\n")
(root / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

os.chdir(tmp)
g = {"display": lambda df: print(df.to_string())}
exec(code[0].replace('RFS_FROM   = "12cls"', 'RFS_FROM = "12cls"'), g)          # CONFIG (local mode)
exec(code[2].replace("SRC = find_v11_root()", f"SRC = r'{root}'"), g)          # DATA
exec(code[3], g)                                                                # CHECK
exec(code[4], g)                                                                # BUILD
g["ARMS"] = ["2cls", "12cls", "2cls_clean"]
for arm in g["ARMS"]:
    y = g["build"](arm)
    d = Path(y).parent
    print(" ", arm, open(y).read().split("names:")[1].split())
    for sp in ("train", "val", "test"):
        imgs = sorted(p.name for p in (d / sp / "images").iterdir())
        print(f"    {sp}: {len(imgs)} imgs", [i for i in imgs if "rfs" in i][:6])
    # nhãn 2 lớp chỉ được có id 0/1
    if arm != "12cls":
        ids = {l.split()[0] for f in (d / "train" / "labels").iterdir() for l in open(f) if l.strip()}
        assert ids <= {"0", "1"}, ids
        assert (d / "train" / "labels" / "b1.txt").read_text().split()[0] == "0"   # helmet giữ, vest/no_vest bỏ
    # test luôn giữ đủ 3 ảnh
    assert len(list((d / "test" / "images").iterdir())) == 3
# 2cls và 12cls phải cùng tập ảnh train (RFS_FROM=12cls)
a = sorted(p.name for p in (tmp / "helmet_2cls_work/data/2cls/train/images").iterdir())
b = sorted(p.name for p in (tmp / "helmet_2cls_work/data/12cls/train/images").iterdir())
assert a == b, (set(a) ^ set(b))
c = sorted(p.name for p in (tmp / "helmet_2cls_work/data/2cls_clean/train/images").iterdir())
assert "c1.jpg" not in c and "c2.jpg" not in c and "c4.jpg" in c, c   # c1,c2: đầu có mask/goggles mà không có nhãn nón
print("ALL CHECKS PASSED")
shutil.rmtree(tmp, ignore_errors=True)
