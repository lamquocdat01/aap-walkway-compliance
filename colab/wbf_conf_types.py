# WBF conf_type variants (RF-DETR + YOLO f0), chosen on val, applied to test. python colab/wbf_conf_types.py (run from colab/)
import sys, json, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.argv=["x"]; sys.path.insert(0,".")
src=open("fn_overlap.py",encoding="utf-8").read()
cut=src.index("GT = {sp: gt_split(sp)")
exec(src[:cut].replace("Path(__file__).resolve().parent", "Path('.').resolve()"))
import ensemble_boxes as eb
GT={sp:gt_split(sp) for sp in ("val","test")}
P={(n,sp):json.loads((RES/t/f"{t}_v1.1_s0_{sp}_preds.json").read_text(encoding="utf-8")) for n,t in RUNS.items() if n!="RT-DETR-L" for sp in ("val","test")}
def run(gt,A,B,ct):
    by=[{},{}]
    for m,D in enumerate((A,B)):
        for d in D:
            if 0<=d["category_id"]<NC: by[m].setdefault(d["image_id"],[]).append(d)
    out=[]
    for im in gt["images"]:
        W,H=im["width"],im["height"]; bl,sl,ll=[],[],[]
        for m in range(2):
            L=by[m].get(im["id"],[])
            bl.append(np.array([[max(0,d["bbox"][0]/W),max(0,d["bbox"][1]/H),min(1,(d["bbox"][0]+d["bbox"][2])/W),min(1,(d["bbox"][1]+d["bbox"][3])/H)] for d in L]).reshape(-1,4))
            sl.append([d["score"] for d in L]); ll.append([d["category_id"] for d in L])
        if not sum(len(b) for b in bl): continue
        bx,sc,lb=eb.weighted_boxes_fusion(bl,sl,ll,weights=[2,1],iou_thr=0.7,skip_box_thr=0.001,conf_type=ct)
        for k in np.argsort(-sc)[:300]:
            x0,y0,x1,y1=bx[k]; out.append({"image_id":im["id"],"category_id":int(lb[k]),"score":float(sc[k]),"bbox":[x0*W,y0*H,(x1-x0)*W,(y1-y0)*H]})
    return out
res={}
for ct in ("max","box_and_model_avg","absent_model_aware_avg"):
    v=coco_map50(GT["val"],run(GT["val"],P[("RF-DETR-S","val")],P[("YOLO26s f0","val")],ct)); res[ct]=v; print("val",ct,round(v,4),flush=True)
best=max(res,key=res.get)
t=coco_map50(GT["test"],run(GT["test"],P[("RF-DETR-S","test")],P[("YOLO26s f0","test")],best))
print("best on val:",best,"test",round(t,4))
json.dump({"val":res,"chosen":best,"test":t},open("results/data_audit/wbf_conf_types.json","w"),indent=1)
