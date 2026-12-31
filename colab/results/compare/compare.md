Merged table — PPE-Unified v1.1 test, every row scored with pycocotools (maxDets 300)

| Direction | Model | Architecture | Freeze | Trainable | mAP50 | mAP50-95 | AP50 no_helmet | Latency b1 (ms) | Train (min) | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | YOLO26s | CNN | 0 | — | 0.5665 | 0.3312 | 0.8956 | 16.19 | 140.8 | 0 |
| 1 (freeze) | YOLO26s | CNN | 5 | 97% | 0.5638 | 0.3264 | 0.8875 | 15.34 | 128.3 | 0 |
| 1 (freeze) | YOLO26s | CNN | 11 | 45% | 0.5551 | 0.3204 | 0.8991 | 15.15 | 124.9 | 0 |
| 1 (freeze) | YOLO26s | CNN | 23 | 9% | 0.4145 | 0.2193 | 0.8477 | 19.03 | 115.9 | 0 |
| 2 (transformer) | RF-DETR-S | Transformer | 0 | — | 0.6315 | 0.3671 | 0.9138 | 52.64 | ≥42.8* | 0 |
| 2 (transformer) | RT-DETR-L | Transformer | 0 | 100% | 0.5734 | 0.3288 | 0.8820 | 44.68 | 394.8 | 0 |

\* last Colab session only: the run was resumed across sessions and RF-DETR logs no per-epoch wall time, so this is a lower bound, not the full training cost.

Reproduction check — Colab re-run vs documented value (same evaluator on both sides)

| Model | Evaluator | Documented mAP50 | Colab mAP50 | Δ | Tolerance | Reproduced |
|---|---|---|---|---|---|---|
| YOLO26s | ultralytics | 0.5791 | 0.5913 | +0.0122 | ±0.0100 | NO |
| RT-DETR-L | ultralytics | 0.5796 | 0.5734 | -0.0062 | ±0.0100 | yes |
| RF-DETR-S | pycocotools | 0.6151 | 0.6315 | +0.0164 | ±0.0100 | NO |

All runs (each with its own evaluator)

| Source | Model | Freeze | Variant | Seeds | mAP50 val | mAP50 test | mAP50-95 test | P | R | Train min |
|---|---|---|---|---|---|---|---|---|---|---|
| colab:h1_yolo26s_f0 | yolo26s | 0 | v1.1 | 0 | 0.6696 | 0.5913 | 0.3431 | 0.5764 | 0.6207 | 140.8 |
| colab:h1_yolo26s_f11 | yolo26s | 11 | v1.1 | 0 | 0.6489 | 0.5716 | 0.3288 | 0.5745 | 0.5866 | 124.9 |
| colab:h1_yolo26s_f23 | yolo26s | 23 | v1.1 | 0 | 0.4836 | 0.4273 | 0.2246 | 0.4593 | 0.3988 | 115.9 |
| colab:h1_yolo26s_f5 | yolo26s | 5 | v1.1 | 0 | 0.6652 | 0.5738 | 0.3315 | 0.5792 | 0.5912 | 128.3 |
| colab:h2_rfdetr-s | rfdetr-s | 0 | v1.1 | 0 | — | — | — | — | — | ≥42.8* |
| colab:h2_rtdetr-l | rtdetr-l | 0 | v1.1 | 0 | 0.6555 | 0.5734 | 0.3286 | 0.5594 | 0.6085 | 394.8 |
| t4 (Kaggle) | rtdetr-l | 0 | v1.1 | 0 | 0.6408 | 0.5796 | 0.3346 | 0.6756 | 0.5902 | 467.0 |
| t4 (Kaggle) | rtdetr-l | 0 | v1fix | 0 | 0.8148 | 0.7901 | 0.4814 | 0.7586 | 0.7563 | 501.3 |
| t4 (Kaggle) | yolo26s | 0 | v1.1 | 0,1 | 0.6588 | 0.5804 ± 0.0019 | 0.3352 ± 0.0007 | 0.5990 | 0.6030 | 119.95 |
| t4 (Kaggle) | yolo26s | 0 | v1fix | 0,1 | 0.8232 | 0.8001 ± 0.0020 | 0.4971 ± 0.0006 | 0.7746 | 0.7530 | 118.8 |

Test AP@50 per class (mean over seeds)

| Source | Model | Variant | boots | gloves | goggles | helmet | mask | no_boots | no_gloves | no_goggles | no_helmet | no_mask | no_vest | vest |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colab:h1_yolo26s_f0 | yolo26s | v1.1 | 0.7897 | 0.6808 | 0.1217 | 0.9040 | 0.9204 | 0.0000 | 0.3709 | 0.2901 | 0.9060 | 0.8204 | 0.4320 | 0.8604 |
| colab:h1_yolo26s_f11 | yolo26s | v1.1 | 0.7947 | 0.6713 | 0.1239 | 0.8993 | 0.8890 | 0.0000 | 0.3160 | 0.2399 | 0.9017 | 0.7770 | 0.3691 | 0.8773 |
| colab:h1_yolo26s_f23 | yolo26s | v1.1 | 0.7809 | 0.5483 | 0.1623 | 0.8151 | 0.5914 | 0.0000 | 0.2107 | 0.0657 | 0.8461 | 0.3546 | 0.1451 | 0.6078 |
| colab:h1_yolo26s_f5 | yolo26s | v1.1 | 0.7814 | 0.6673 | 0.1151 | 0.8903 | 0.9370 | 0.0000 | 0.3186 | 0.2450 | 0.8994 | 0.7307 | 0.4449 | 0.8564 |
| colab:h2_rfdetr-s | rfdetr-s | v1.1 | — | — | — | — | — | — | — | — | — | — | — | — |
| colab:h2_rtdetr-l | rtdetr-l | v1.1 | 0.8241 | 0.6603 | 0.2024 | 0.9002 | 0.9132 | 0.0010 | 0.3603 | 0.2939 | 0.8820 | 0.6995 | 0.3236 | 0.8201 |
| t4 (Kaggle) | rtdetr-l | v1.1 | 0.8134 | 0.6617 | 0.1561 | 0.8893 | 0.8761 | 0.0000 | 0.3398 | 0.2833 | 0.9077 | 0.7595 | 0.4174 | 0.8513 |
| t4 (Kaggle) | rtdetr-l | v1fix | 0.8727 | 0.7910 | 0.9286 | 0.9336 | 0.9290 | 0.0339 | 0.8324 | 0.8305 | 0.9340 | 0.9714 | 0.5000 | 0.9245 |
| t4 (Kaggle) | yolo26s | v1.1 | 0.7867 | 0.6763 | 0.0748 | 0.8983 | 0.9155 | 0.0000 | 0.3502 | 0.2937 | 0.9116 | 0.7873 | 0.4117 | 0.8597 |
| t4 (Kaggle) | yolo26s | v1fix | 0.8915 | 0.8269 | 0.9208 | 0.9553 | 0.9204 | 0.0072 | 0.8763 | 0.8514 | 0.9300 | 0.9644 | 0.5375 | 0.9200 |
