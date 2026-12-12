"""Fixed-model comparison table (P7B, 17-11-2026) from results/e2pp/e2pp_cluster.json -> generated/tab_e2pp_cluster.tex.

usage: python -u scripts/e2pp_cluster_table.py <latex_source dir>
"""
import json
import sys
from pathlib import Path

paper = Path(sys.argv[1])
R = json.loads((paper / "generated" / "numbers.json").read_text(encoding="utf-8"))["e2pp_cluster"]
S = R["subsets"]
M = [("yolo26s_s0", "YOLO26s s0"), ("yolo26s_s1", "YOLO26s s1"), ("rtdetr-l_s0", "RT-DETR-L s0")]
ROWS = [  # pair key, label, subset a, subset b
    ("leaked_vs_clean", r"Scene-shared vs.\ scene-disjoint", "leaked", "clean"),
    ("leaked_2b_vs_clean", r"\quad sequence-only groups vs.\ scene-disjoint", "leaked_2b", "clean"),
    ("leaked_2a_vs_clean", r"\quad copy-linked groups vs.\ scene-disjoint", "leaked_2a", "clean"),
    ("copy_in_vs_nocopy_in", r"Own copy vs.\ none, within scene-shared", "copy_in", "nocopy_in"),
    ("leaked_tv_vs_clean_tv", r"Scene-shared incl.\ validation partners", "leaked_tv", "clean_tv"),
]
sep = lambda x: f"{x:,}".replace(",", "{,}")
fd = lambda v, ci: f"${100 * v:+.1f}$ [${100 * ci[0]:+.1f}$, ${100 * ci[1]:+.1f}$]"
L = [r"\begin{table}[tp]", r"\centering\footnotesize",
     r"\caption{Fixed-model comparison on the v1 test split: the same detectors (trained on the v1 split with "
     r"corrected labels) on subsets of one test set. Scene-shared: the image's near-duplicate group (exact $\cup$ "
     r"copy level $\cup$ sequence level) also has training images; scene-disjoint: all other test images. "
     r"Sequence-only groups reach the training split through sequence-level links alone; copy-linked groups "
     r"contain an exact or copy-level train--test link. Own copy: the image itself has an exact or copy-level "
     r"training partner. $\Delta$ = mAP@50 difference in points over the classes with at least "
     + str(R["min_gt_per_class"]) + r" boxes in both subsets; 95\% interval from "
     + sep(R["n_boot"]) + r" bootstrap resamples of whole groups. Images (groups) of the first subset, then the second.}",
     r"\label{tab:e2pp}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lrrccc}", r"\toprule",
     r"Comparison & Images (groups) & Cls. & " + " & ".join(m[1] for m in M) + r" \\", r"\midrule"]
for pk, lab, a, b in ROWS:
    r0 = R["models"][M[0][0]]["pairs"][pk]
    size = (f"{sep(S[a]['images'])} ({sep(S[a]['groups'])}) / {sep(S[b]['images'])} ({sep(S[b]['groups'])})")
    cells = [fd(R["models"][m]["pairs"][pk]["delta"]["mAP50"], R["models"][m]["pairs"][pk]["delta"]["ci95_mAP50"]) for m, _ in M]
    L.append(f"{lab} & {size} & {len(r0['classes'])} & " + " & ".join(cells) + r" \\")
pk = "leaked_vs_clean"
cells = [fd(R["models"][m]["pairs"][pk]["delta"]["mAP50_95"], R["models"][m]["pairs"][pk]["delta"]["ci95_mAP50_95"]) for m, _ in M]
L += [r"\midrule", r"Scene-shared vs.\ scene-disjoint, mAP@50--95 & & & " + " & ".join(cells) + r" \\",
      r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(paper / "generated" / "tab_e2pp_cluster.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("wrote", paper / "generated" / "tab_e2pp_cluster.tex")
