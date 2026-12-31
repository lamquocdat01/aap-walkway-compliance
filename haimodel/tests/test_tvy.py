import json, os, sys, ast, tempfile, random
from pathlib import Path
from PIL import Image
sys.path.insert(0, sys.argv[1]); import make_notebooks as M

for slug, (book, _) in M.NOTEBOOKS.items():
    for c in book["cells"]:
        if c["cell_type"] == "code":
            ast.parse("\n".join(l for l in "".join(c["source"]).splitlines() if not l.startswith("%")))
print("syntax ok")

NAMES = ["helmet", "no_helmet", "vest", "no_vest", "gloves", "no_gloves", "goggles", "no_goggles", "boots", "no_boots", "mask", "no_mask"]
tmp = Path(tempfile.mkdtemp()); root = tmp / "in" / "ds" / "v1.1"; rnd = random.Random(1)
for sp, n in (("train", 60), ("val", 20), ("test", 15)):
    (root / sp / "images").mkdir(parents=True); (root / sp / "labels").mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (640, 480)).save(root / sp / "images" / f"{sp}{i}.jpg")
        cls = rnd.sample(range(12), rnd.randint(0, 3)) if i % 4 else [2]
        (root / sp / "labels" / f"{sp}{i}.txt").write_text("".join(f"{c} {rnd.uniform(.2,.8):.3f} {rnd.uniform(.2,.8):.3f} 0.1 0.15\n" for c in cls))
(root / "manifest.csv").write_text("file,split,source,group_v11\nx,train,A,g1\n")
(root / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))

os.chdir(tmp); os.environ["EXP_INPUT"] = str(tmp / "in")
g = {"NB_TAG": "T_"}
exec(M.SEED_CELL + M.COMMON, g); exec(M.EVAL, g)
g["QUICK_TEST"] = False
f = g["lowdata_files"](8); f6 = g["lowdata_files"](12); print("pool sizes", len(f["train"]), len(f6["train"]))
assert set(f["train"]) <= set(f6["train"]) and len(f["train"]) == 8, "nested"
assert len(f["test"]) == 15
dy = g["write_dataset"](str(tmp / "low20"), f, ["helmet", "no_helmet"]); dst = os.path.dirname(dy)
ids = {l.split()[0] for p in Path(dst, "train", "labels").iterdir() for l in open(p) if l.strip()}
assert ids <= {"0", "1"}, ids
gt = g["coco_gt"](dst, ["helmet", "no_helmet"]); g["TEST_DIR"] = f"{dst}/test/images"
assert gt["images"][0]["width"] == 640 and gt["images"][0]["height"] == 480

def perfect(paths):  # trả lại đúng box thật -> AP phải = 1
    out = []
    for p in paths:
        fn = os.path.basename(p); im = next(i for i in gt["images"] if i["file_name"] == fn)
        a = [x for x in gt["annotations"] if x["image_id"] == im["id"]]
        out.append(([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]] for x in a],
                     [0.9] * len(a), [["helmet", "no_helmet"][x["category_id"] - 1] for x in a]))
    return out
r = g["coco_eval"](gt, g["dets_from"](perfect, gt, ["helmet", "no_helmet"], chunk=4), ["helmet", "no_helmet"])
print("perfect:", r)
assert r["mAP50"] == 1.0 and r["mAP50_95"] == 1.0, r
def shifted(paths):
    return [([[b[0]+40,b[1],b[2]+40,b[3]] for b in x], s, c) for x, s, c in perfect(paths)]
r2 = g["coco_eval"](gt, g["dets_from"](shifted, gt, ["helmet", "no_helmet"], chunk=4), ["helmet", "no_helmet"]); print("shifted:", r2)
assert r2["mAP50"] < 1.0
dy12 = g["write_dataset"](str(tmp / "full12"), {s: g["images"](s) for s in ("train", "val", "test")}, NAMES, rfs=True)
print("ALL CHECKS PASSED")
# --- seed / sampling checks ---
it = [f"i{k}" for k in range(100)]; gr = [k // 7 for k in range(100)]; lb = [k % 3 for k in range(100)]
assert g["sample_simple"](it, 10, "x") == g["sample_simple"](list(reversed(it)), 10, "x")      # không phụ thuộc thứ tự vào
assert set(g["sample_simple"](it, 10, "x")) <= set(g["sample_simple"](it, 30, "x"))            # lồng nhau
assert g["sample_simple"](it, 10, "x") != g["sample_simple"](it, 10, "y")
st = g["sample_stratified"](it, lb, 30, "s"); assert len(st) == 30 and sorted(sum(1 for x in st if int(x[1:]) % 3 == c) for c in range(3)) == [10, 10, 10]
cl = g["sample_cluster"](it, gr, 20, "c"); gs = {int(x[1:]) // 7 for x in cl}
assert all(f"i{k}" in cl for k in range(100) if k // 7 in gs)                                   # nguyên nhóm
fo = g["group_kfold"](it, gr, 5, "f"); assert sum(map(len, fo)) == 100
assert all(not ({int(x[1:]) // 7 for x in a} & {int(x[1:]) // 7 for x in b}) for i, a in enumerate(fo) for b in fo[i+1:])
rj = json.load(open(os.path.join(g["WORK"], "results", "repro.json"))); assert "low20/train" in rj["data"], rj.keys()
print("SEED CHECKS PASSED", json.dumps(rj["data"]["low20/train"]))
