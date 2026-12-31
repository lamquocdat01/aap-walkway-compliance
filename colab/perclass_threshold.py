# Per-class confidence thresholds chosen on val, applied to test (reuses fn_overlap.py). python colab/perclass_threshold.py (run from colab/)
import json, numpy as np
from pathlib import Path
src=open("fn_overlap.py",encoding="utf-8").read(); cut=src.index("GT = {sp: gt_split(sp)")
exec(src[:cut].replace("Path(__file__).resolve().parent","Path('.').resolve()"))
GT={sp:gt_split(sp) for sp in ("val","test")}
GRID=np.round(np.arange(0.05,0.951,0.01),2)
def stats(gt,P):
    """per class, per grid thr: TP, FP, nGT (greedy matching like detected())."""
    S=np.zeros((NC,len(GRID),2)); ngt=np.zeros(NC)
    for a in gt["annotations"]: ngt[a["category_id"]]+=1
    g_by={}
    for a in gt["annotations"]: g_by.setdefault((a["image_id"],a["category_id"]),[]).append(a["bbox"])
    by={}
    for d in P:
        if d["score"]>=0.05 and 0<=d["category_id"]<NC: by.setdefault((d["image_id"],d["category_id"]),[]).append((d["score"],d["bbox"]))
    for key,L in by.items():
        L=sorted(L,key=lambda t:-t[0])[:300]; gs=np.array(g_by.get(key,[]),float).reshape(-1,4); used=np.zeros(len(gs),bool)
        tp=[]
        for s,b in L:
            ok=0
            if len(gs):
                o=iou(np.array(b,float),gs); o[used]=-1; j=int(o.argmax())
                if o[j]>=0.5: used[j]=True; ok=1
            tp.append((s,ok))
        # greedy matching at a higher threshold = same order restricted to s>=thr (matches only among higher-score dets)
        for gi,th in enumerate(GRID):
            kept=[(s,ok) for s,ok in tp if s>=th]
            # rematch restricted set
            used2=np.zeros(len(gs),bool); t_=0
            for s,b in L:
                if s<th: break
                if len(gs):
                    o=iou(np.array(b,float),gs); o[used2]=-1; j=int(o.argmax())
                    if o[j]>=0.5: used2[j]=True; t_+=1
            S[key[1],gi,0]+=t_; S[key[1],gi,1]+=len(kept)-t_
    return S,ngt
def micro(S,ngt,idx):
    tp=sum(S[c,idx[c],0] for c in range(NC)); fp=sum(S[c,idx[c],1] for c in range(NC)); n=ngt.sum()
    p=tp/max(tp+fp,1); r=tp/n; return round(p,4),round(r,4),round(2*p*r/max(p+r,1e-9),4)
out={}
for n,t in RUNS.items():
    Sv,nv=stats(GT["val"],json.loads((RES/t/f"{t}_v1.1_s0_val_preds.json").read_text(encoding="utf-8")))
    St,nt=stats(GT["test"],json.loads((RES/t/f"{t}_v1.1_s0_test_preds.json").read_text(encoding="utf-8")))
    g=int(np.argmin(abs(GRID-thr[t])))
    # per-class thr: maximise class F1 on val
    idx=[]
    for c in range(NC):
        tp,fp=Sv[c,:,0],Sv[c,:,1]; f1=2*tp/np.maximum(2*tp+fp+(nv[c]-tp),1); idx.append(int(f1.argmax()))
    out[n]={"global_thr":thr[t],"test_global(P,R,F1)":micro(St,nt,[g]*NC),"test_perclass(P,R,F1)":micro(St,nt,idx),
            "perclass_thr":{names[c]:float(GRID[idx[c]]) for c in range(NC)},
            "goggles_recall_global_vs_perclass":[round(St[6,g,0]/nt[6],3),round(St[6,idx[6],0]/nt[6],3)]}
    print(n,{k:v for k,v in out[n].items() if k!="perclass_thr"})
json.dump(out,open("results/data_audit/perclass_threshold.json","w"),indent=1)
