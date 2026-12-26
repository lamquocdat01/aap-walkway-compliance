# PROCESS: Toàn bộ thực nghiệm model PPE (tiến trình và kết quả)

> File này là **nguồn duy nhất** để biết thực nghiệm đang tới đâu. Cập nhật mỗi khi có mốc mới.
> Chi tiết kỹ thuật: `colab/EXPERIMENT_PLAN.md` · dataset: `colab/DATASET_REPORT.md` · cách chạy: `colab/README.md`.
> Hướng 2 lớp: `colab/HELMET_2CLS.md`. Mọi đường dẫn trong file này tính từ thư mục gốc của repo.
> Giờ ghi theo **giờ Việt Nam (UTC+7)**.

**Cập nhật lần cuối:** 26/12/2026 · **TRẠNG THÁI: ✅ HOÀN TẤT.** Đã xong 6/6 run chính (12 lớp), 2 run ablation, 2 run hướng 2 lớp, kiểm tra rò rỉ, kiểm toán dữ liệu và phân tích False Negative / Ensemble. Không còn job nào chạy.

**Mục lục:** Bảng chốt · A. Thông số train · B. Dữ liệu và mất cân bằng lớp · C. Chống rò rỉ · D. Kiểm toán dữ liệu và ablation · E. False Negative / Ensemble · **F. Hướng 2 lớp helmet / no_helmet** · 1–3. Mục tiêu, trạng thái, kết quả chi tiết · 4. Nhật ký · 5. Kaggle (đã bỏ) · 6. Lệnh

**Tóm tắt các mốc mới (20–25/12):**
- **Mục F. Hướng 2 lớp (25/12):** chỉ train `helmet` / `no_helmet` cho kết quả **ngang** bản 12 lớp ở cả YOLO26s (−0,002) và RF-DETR-S (−0,004). Ở mức ảnh, YOLO26s 2 lớp kém hơn một chút. Lý do chọn 2 lớp chỉ là gọn.
- **Mục C. Chống rò rỉ test:** split v1.1 sạch trên pixel, chỉ 1 cặp gần trùng trong 1.795 ảnh test.
- **Mục D. Kiểm toán dữ liệu:**
  - Bảng chính được chấm lại độc lập từ nhãn gốc: khớp pycocotools.
  - Bootstrap CI: RF-DETR hơn YOLO26s **+6,5 điểm [+5,1; +7,7]**, có ý nghĩa thống kê.
  - RFS và class-weighted loss **không cải thiện đo được**.
  - Lỗi tập trung ở nhãn goggles / no_gloves và vật nhỏ.
- **Mục E. Ensemble:** các model bỏ sót **cùng** đối tượng (Jaccard FN 0,74), ensemble tốt nhất chỉ +0,24 điểm → **không làm Ensemble, đổi hướng** sang ngưỡng theo class, chuẩn hoá nhãn, độ phân giải cao hơn.

## ⭐ BẢNG KẾT QUẢ CHỐT: BASELINE (PPE_04 của anh Đạt) + 6 MODEL + 2 ABLATION + 2 RUN 2 LỚP (đã đo xong, không cần chạy lại)

**Điều kiện đo:**

| Điều kiện | Giá trị |
|---|---|
| Tập test | PPE-Unified **v1.1** test: 1.795 ảnh, 5.216 box, 12 lớp |
| Phần cứng | GPU Tesla T4 (Colab) |
| Seed | 0 |
| Checkpoint | tốt nhất trên val |
| Thư viện | ultralytics 8.4.249, rfdetr 1.13.2, torch 2.14.1+cu130 |

### BẢNG CHÍNH (1): 12 lớp, mỗi model một dòng

| # | Model | Kiến trúc / phương pháp phát hiện | Record train | Record test | Thông số train ⁶ | Xử lý mất cân bằng class | **mAP@50** | **Accuracy** | **Precision** | **Recall** | **F1** | **AUC-ROC** | **Log loss** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1** | **BASELINE: anh Đạt, PPE_04 (YOLO26s)**, theo `DDM501_AAP_Walkway_Compliance_v3.pdf` (slide 19, 20, 22) | CNN, one-stage (họ YOLO), anchor-free; backbone + neck CNN; end-to-end, không cần NMS (YOLO26) | **12.566 ảnh**, PPE-Unified **v1** (slide 19, 20); RFS lớp hiếm trên train | **1.795 ảnh / 5.114 box**, PPE-Unified **v1** test (slide 20) | epochs 30<br>batch 16 · imgsz 640<br>optimizer `auto` ⁴; lr0 0,01<br>lrf 0,01 · weight_decay 0,0005 · warmup_epochs 3 *(mặc định)*<br>cos_lr False *(mặc định)*<br>mosaic 1,0 · mixup 0,0 · scale 0,5 · translate 0,1 · fliplr 0,5 · close_mosaic 10 *(mặc định)*<br>seed 2<br>train 100% (không freeze), chỉnh tham số trên val, test chạy 1 lần (slide 19; notebook `E4_MultiSeed_YOLO26s.ipynb`) | RFS t = 0,15, cap 4 trên train (E4 `prepare_dataset(use_rfs=True)`); không class weight<br>Số ảnh lớp hiếm trên train **v1**: không có trong tài liệu của anh Đạt (split v1 khác v1.1) | **0,7944** ⁵ | không đo | 0,7757 ³ | 0,7377 ³ | 0,7562 ³ | không đo | không đo |
| 2 | YOLO26s, freeze 0 (chạy lại trên v1.1) | CNN, one-stage (họ YOLO), anchor-free; backbone + neck CNN; end-to-end, không cần NMS (YOLO26) | 12.566 ảnh / 35.735 box, PPE-Unified v1.1 (sau RFS: 14.489 ảnh / 42.555 box) | 1.795 ảnh / 5.216 box, PPE-Unified v1.1 test | epochs 30 (patience 10; tốt nhất epoch 23)<br>batch 16 · imgsz 640<br>optimizer `auto` → AdamW; lr0 0,01 khai báo, `auto` dùng thực tế 0,000625<br>lrf 0,01 · weight_decay 0,0005 · warmup_epochs 3<br>cos_lr False<br>mosaic 1,0 · mixup 0,0 · scale 0,5 · translate 0,1 · fliplr 0,5 · close_mosaic 10<br>seed 0<br>freeze 0, train 100% tham số | RFS trên train (t = 0,15, cap 4); không class weight (`cls_pw=0`)<br>**Lớp hiếm** (được RFS nhân bản, r_c ≥ 1,5): no_vest, boots, no_boots, mask, no_mask<br>**Số ảnh train chứa ≥ 1 lớp hiếm: 1.895 / 12.566 (15,1%)**, sau RFS thành 3.818 lượt ảnh (+1.923 bản sao)<br>Theo lớp (ảnh gốc → sau RFS): no_vest 419 → 840 · boots 359 → 718 · **no_boots 14 → 56** · mask 338 → 676 · no_mask 809 → 1.618 | 0,5665 | 0,7214 | 0,6311 | 0,8442 | 0,7222 | 0,8368 | 0,5239 |
| 3 | YOLO26s, freeze 5 | CNN, one-stage (họ YOLO), anchor-free; backbone + neck CNN; end-to-end, không cần NMS (YOLO26) | như #2 | như #2 | epochs 30 (patience 10; tốt nhất epoch 21)<br>batch 16 · imgsz 640<br>optimizer `auto` → AdamW; lr0 0,01 khai báo, `auto` dùng thực tế 0,000625<br>lrf 0,01 · weight_decay 0,0005 · warmup_epochs 3<br>cos_lr False<br>mosaic 1,0 · mixup 0,0 · scale 0,5 · translate 0,1 · fliplr 0,5 · close_mosaic 10<br>seed 0<br>freeze 5 module đầu, train 97% tham số | như #2 | 0,5638 | 0,7465 | 0,6609 | 0,8403 | 0,7399 | 0,8382 | 0,5219 |
| 4 | YOLO26s, freeze 11 | CNN, one-stage (họ YOLO), anchor-free; backbone + neck CNN; end-to-end, không cần NMS (YOLO26) | như #2 | như #2 | epochs 30 (patience 10; tốt nhất epoch 30)<br>batch 16 · imgsz 640<br>optimizer `auto` → AdamW; lr0 0,01 khai báo, `auto` dùng thực tế 0,000625<br>lrf 0,01 · weight_decay 0,0005 · warmup_epochs 3<br>cos_lr False<br>mosaic 1,0 · mixup 0,0 · scale 0,5 · translate 0,1 · fliplr 0,5 · close_mosaic 10<br>seed 0<br>freeze 11 module (cả backbone), train 45% | như #2 | 0,5551 | 0,7265 | 0,6525 | 0,7753 | 0,7086 | 0,8153 | 0,5524 |
| 5 | YOLO26s, freeze 23 | CNN, one-stage (họ YOLO), anchor-free; backbone + neck CNN; end-to-end, không cần NMS (YOLO26) | như #2 | như #2 | epochs 30 (patience 10; tốt nhất epoch 30)<br>batch 16 · imgsz 640<br>optimizer `auto` → AdamW; lr0 0,01 khai báo, `auto` dùng thực tế 0,000625<br>lrf 0,01 · weight_decay 0,0005 · warmup_epochs 3<br>cos_lr False<br>mosaic 1,0 · mixup 0,0 · scale 0,5 · translate 0,1 · fliplr 0,5 · close_mosaic 10<br>seed 0<br>freeze 23 module (chỉ train head), train 9% | như #2 | 0,4145 | 0,6641 | 0,6303 | 0,5247 | 0,5726 | 0,7320 | 0,6755 |
| 6 | **RF-DETR-S** | **Transformer-based, họ DETR; backbone DINOv2** (ViT-S windowed, patch 16, đặc trưng P4); decoder 3 lớp, 300 query; **end-to-end object detection** (ghép cặp Hungarian, không NMS) | như #2 | như #2 | epochs 30 tối đa (patience 10), dừng sớm ở 18, tốt nhất epoch 7<br>batch 8 × grad_accum 2 = 16 · imgsz 640<br>optimizer AdamW; lr0 1e-4 (lr_encoder 1,5e-4, ViT layer decay 0,8)<br>lrf: không có (lr_scheduler `step`) · weight_decay 0,0001 · warmup_epochs 0<br>cos_lr: không (scheduler `step`)<br>mosaic: không có · mixup: không có · close_mosaic: không áp dụng<br>scale: multi-scale theo batch + scale_jitter + expanded_scales · translate: không có tham số riêng · fliplr: theo augmentation mặc định rfdetr 1.13.2 (`aug_config=None`)<br>seed 0<br>EMA 0,993; train 100% | RFS như #2; loss mặc định RF-DETR, không class weight | **0,6315** | **0,7577** | 0,6690 | **0,8610** | **0,7530** | **0,8536** | **0,4710** |
| 7 | RT-DETR-L | **Transformer-based, họ DETR** (RT-DETR): backbone CNN HGNetv2 + hybrid encoder + transformer decoder; **end-to-end object detection** (không NMS) | như #2 | như #2 | epochs 30 tối đa (patience 10), dừng sớm ở 24, tốt nhất epoch 14<br>batch 8 · imgsz 640<br>optimizer AdamW; lr0 0,0001<br>lrf 0,01 · weight_decay 0,0005 · warmup_epochs 3<br>cos_lr False<br>mosaic 1,0 · mixup 0,0 · scale 0,5 · translate 0,1 · fliplr 0,5 · close_mosaic 10<br>seed 0<br>train 100% | như #2 | 0,5734 | 0,7287 | 0,6560 | 0,7727 | 0,7096 | 0,8296 | 0,5467 |
| 8 | YOLO26s, **không RFS** (ablation) | CNN, one-stage (họ YOLO), như #2 | 12.566 ảnh / 35.735 box, PPE-Unified v1.1 (không nhân bản) | như #2 | epochs 30 (patience 10; tốt nhất epoch 28)<br>các thông số còn lại như #2 (seed 0, freeze 0) | **Không xử lý gì** (không RFS, không class weight) | 0,5653 | 0,7487 | **0,6713** | 0,8117 | 0,7349 | 0,8309 | 0,5446 |
| 9 | YOLO26s, **RFS + class weight** (ablation) | CNN, one-stage (họ YOLO), như #2 | như #2 | như #2 | epochs 30 (patience 10; tốt nhất epoch 22)<br>các thông số còn lại như #2 (seed 0, freeze 0) | RFS như #2 + class-weighted loss `cls_pw=0,5` (no_boots ×3,87) | 0,5717 | 0,7237 | 0,6370 | 0,8273 | 0,7198 | 0,8268 | 0,5215 |

### BẢNG CHÍNH (2): hướng 2 lớp nón, so với bản 12 lớp

**Không so bảng này với bảng trên.** Ở đây chỉ chấm `helmet` / `no_helmet`, và ảnh "vi phạm" là ảnh có ít nhất một box `no_helmet` (188 / 1.795 ảnh test). Bản 12 lớp được chấm lại theo đúng cách này, ngưỡng cũng chọn lại trên val.

| Model | Số lớp train | mAP@50 (2 lớp nón) | Accuracy | Precision | Recall | F1 | AUC-ROC | Log loss | Ảnh vi phạm: đúng / bỏ sót | Báo nhầm |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26s (#2) | 12 | 0,8996 | 0,9226 | 0,5848 | 0,8989 | 0,7086 | 0,9695 | 0,1603 | 169 / 19 | 120 |
| **YOLO26s 2 lớp** | 2 | 0,8972 | 0,9164 | 0,5669 | 0,8564 | 0,6822 | 0,9555 | 0,1890 | 161 / 27 | 123 |
| RF-DETR-S (#6) | 12 | 0,9134 | 0,9242 | 0,5884 | 0,9202 | 0,7178 | 0,9737 | 0,1707 | 173 / 15 | 121 |
| **RF-DETR-S 2 lớp** | 2 | 0,9098 | 0,9220 | 0,5805 | 0,9202 | 0,7119 | 0,9801 | 0,1570 | 173 / 15 | 125 |

- **mAP@50** (chỉ số chính, luật đặt trước): 2 lớp **ngang** 12 lớp ở cả hai model.
- **Mức ảnh, YOLO26s:** bản 2 lớp **kém hơn một chút**, bỏ sót 27 ảnh vi phạm so với 19.
- **Mức ảnh, RF-DETR-S:** hai bản ngang nhau, cùng bỏ sót 15 ảnh.
- Khoảng tin cậy và cách hiểu: mục F.3. Script: `colab/cls_metrics_extra.py`.

⁶ **Nguồn thông số train:** #2–#5 và #7 lấy từ dòng `engine/trainer:` trong log Colab (`python colab/extract_settings.py`); #6 lấy từ `args` lưu trong checkpoint `colab/results/h2_rfdetr-s/h2_rfdetr-s_v1.1_s0_best.pth`. RF-DETR không có các tham số mosaic, mixup, close_mosaic, translate, lrf, cos_lr kiểu Ultralytics. #1: notebook E4 chỉ đặt epochs, imgsz, batch, seed, lr0; các giá trị ghi *(mặc định)* là mặc định của Ultralytics (giống log #2), không có log train PPE_04 để kiểm chứng.

⁵ **mAP@50:**
- **#1:** Ultralytics `model.val`, tính trên test **v1** (`ppe04_vs_ppe01_eval.json`: 0,7944; slide 20 ghi 0,794).
- **#2–#7:** pycocotools, tính trên test **v1.1**.
- Hai nhóm khác cả tập test lẫn công cụ chấm, nên **không trừ thẳng cho nhau được**. Đo bằng Ultralytics trên v1.1 thì: #2 đạt 0,5913, #3 0,5738, #4 0,5716, #5 0,4273, #7 0,5734; #6 (RF-DETR) không có số Ultralytics. Anh Đạt đo cùng cấu hình YOLO26s trên v1.1 được 0,5804 (2 seed; slide 20: "split v1.1… đạt 0,580").

**Nguồn dòng #1 (baseline)** (dữ liệu của anh Đạt lấy từ `DDM501_AAP_Walkway_Compliance_v3.pdf`):

| Nội dung | Slide v3 | Giá trị | File số liệu gốc |
|---|---|---|---|
| Phiên bản, dữ liệu train | 19 | PPE_04 (08/2026), PPE-Unified v1: 3 nguồn A, B, C, 12 lớp, 12.566 ảnh; train lại 30 epoch, chỉnh tham số trên val, test chạy 1 lần | `ppe/results/PPE04_vs_PPE01_eval.md` |
| Tập test, mAP@50 | 20 | PPE-Unified v1 test: 1.795 ảnh, 5.114 box; **mAP@50 0,794 (12 lớp)** | `ppe/results/ppe04_vs_ppe01_eval.json`: mAP50 0,7944, mAP50-95 0,4851, **P 0,7757, R 0,7377** |
| So với PPE_01 | 22 | +10,1 điểm mAP@50 trên 8 lớp chung (0,897 so với 0,796) | như trên |
| Ghi chú của anh Đạt | 20 | "Trên split v1.1 chặt hơn của bài báo, cùng kiến trúc đạt 0,580" | `ppe/benchmark/results/t4/yolo26s/state.json` |

- **Accuracy, AUC-ROC, Log loss: anh Đạt không đo** (bản v3 và file eval chỉ có mAP, P, R). Cũng **không tính bù được**: trọng số `yolo26s_PPE_04.pt` không có trong repo và file dự đoán không được lưu.
- ³ Precision và Recall do **Ultralytics** tính trên từng box (`mP`, `mR` trong file eval). F1 = 2PR/(P+R) tính từ hai số này. Các cột P/R/F1 của dòng #2–#7 tính theo ảnh, nên **không so trực tiếp** được; để so cùng cách đo, xem bảng ngay dưới.
- ⁴ Notebook E4 gọi `train(..., lr0=0.01)` và không đặt optimizer. Theo quy tắc của Ultralytics (cùng cơ chế với run #1), `auto` khi đó chọn AdamW lr 0,000625, nên lr0 0,01 không được dùng. Đây là suy ra từ code, không có log train của PPE_04 để kiểm chứng.

⚠️ **Baseline #1 đo trên tập test khác với #2–#7:**
- #1 dùng **v1 test** (5.114 box); các dòng #2–#7 dùng **v1.1 test** (5.216 box).
- v1 còn ảnh trùng cảnh giữa train và test, nên điểm cao hơn thực tế. Chính slide 20 và 23 của anh Đạt ghi: cùng kiến trúc, trên v1.1 chỉ đạt **0,580** (split cũ báo 0,800).

**So sánh cùng cách đo (Ultralytics, theo box): số của anh Đạt và bản chạy lại trên Colab**

| Model | Nguồn | Tập test | Seed | mAP50 | mAP50-95 | Precision | Recall | F1 (từ P, R) |
|---|---|---|---|---|---|---|---|---|
| YOLO26s **PPE_04** | **Anh Đạt, v3 slide 20** (`ppe04_vs_ppe01_eval.json`) | v1 (1.795 ảnh / 5.114 box) | 2 | **0,7944** (slide: 0,794) | 0,4851 | 0,7757 | 0,7377 | 0,7562 |
| YOLO26s | Anh Đạt, v3 slide 20 ghi chú "split v1.1 đạt 0,580" (`t4/yolo26s/state.json`) | v1.1 (1.795 ảnh / 5.216 box) | 0, 1 | 0,5804 | 0,3352 | 0,5990 | 0,6030 | 0,6010 |
| YOLO26s f0 | Colab chạy lại (#2) | v1.1 | 0 | 0,5913 | 0,3431 | 0,5764 | 0,6207 | 0,5977 |
| RT-DETR-L | Colab chạy lại (#7) | v1.1 | 0 | 0,5734 | 0,3286 | 0,5594 | 0,6085 | 0,5829 |
| RF-DETR-S | Colab chạy lại (#6) | v1.1 | 0 | 0,6315 (pycocotools) | 0,3671 | không có | không có | không có |

**Kết luận khi so với số của anh Đạt (v3):**
- PPE_04 đạt 0,794 trên **v1 test**. Trên **v1.1 test** (không trùng cảnh), cùng kiến trúc chỉ đạt 0,580–0,591: con số của anh Đạt (0,580) và bản chạy lại (0,591) khớp nhau.
- Khoảng chênh 0,794 → 0,58 là do **cách chia dữ liệu**, không phải do model. Chính slide 23 của anh Đạt ghi "rò rỉ thổi điểm thêm 6,4 đến 10,1 điểm".
- Trên cùng v1.1 test, RF-DETR-S (#6) là model tốt nhất.

**Cách tính 6 chỉ số** (`python colab/cls_metrics.py`, kết quả trong `colab/results/compare/cls_metrics.json`). Bài toán là phân loại từng ảnh test: ảnh có người **vi phạm PPE** hay không (có ít nhất một box `no_*`).
- Tập test có 1.795 ảnh: 770 ảnh vi phạm, 1.025 ảnh không vi phạm.
- **Xác suất vi phạm** của một ảnh = confidence cao nhất trong các box `no_*` mà model dự đoán (bằng 0 nếu model không đoán box `no_*` nào).
- **Accuracy, Precision, Recall, F1:** ảnh được coi là vi phạm khi xác suất ≥ ngưỡng của model. Ngưỡng chọn trên **val**, không chỉnh trên test.
- **AUC-ROC và Log loss:** tính thẳng từ xác suất, không cần ngưỡng. Log loss càng **thấp** càng tốt.

**Chỉ số bổ sung:**

| # | Model | mAP50 | mAP50-95 | AUC-ROC trung bình 12 class | Log loss trung bình 12 class | Latency (ms/ảnh) |
|---|---|---|---|---|---|---|
| 1 | Baseline PPE_04 (anh Đạt, test v1) | 0,7944 | 0,4851 | không đo | không đo | không đo |
| 2 | YOLO26s f0 | 0,5665 | 0,3312 | 0,8803 | 0,4036 | 16,2 |
| 3 | YOLO26s f5 | 0,5638 | 0,3264 | 0,8818 | 0,4057 | 15,3 |
| 4 | YOLO26s f11 | 0,5551 | 0,3204 | 0,8806 | 0,3795 | 15,2 |
| 5 | YOLO26s f23 | 0,4145 | 0,2193 | 0,8571 | 0,2416 | 19,0 |
| 6 | RF-DETR-S | **0,6315** | **0,3671** | **0,9544** | **0,1516** | 52,6 |
| 7 | RT-DETR-L | 0,5734 | 0,3288 | 0,9379 | 0,1791 | 44,7 |

- **mAP:** chỉ số chuẩn của bài toán detection, chấm bằng pycocotools.
- **AUC-ROC / Log loss 12 class:** với mỗi lớp, phân loại ảnh có chứa lớp đó hay không, rồi lấy trung bình 12 lớp.
- **Không so log loss giữa các họ model.** Log loss 12 class của YOLO26s f23 thấp vì model này cho confidence thấp đồng loạt, không phải vì tốt hơn (AUC của nó thấp nhất). YOLO và DETR hiệu chỉnh confidence khác nhau, nên log loss chỉ nên so trong cùng một họ model.

**Bảng phụ: Precision / Recall / F1 tính theo từng box** (chỉ số detection; box đúng khi IoU ≥ 0,5; cùng ngưỡng như trên):

| # | Model | Precision box | Recall box | F1 box | Det. accuracy TP/(TP+FP+FN) |
|---|---|---|---|---|---|
| 2 | YOLO26s f0 | 0,7011 | 0,7343 | 0,7173 | 0,5592 |
| 3 | YOLO26s f5 | 0,7133 | 0,7266 | 0,7199 | 0,5624 |
| 4 | YOLO26s f11 | 0,7286 | 0,6980 | 0,7130 | 0,5540 |
| 5 | YOLO26s f23 | 0,6400 | 0,5807 | 0,6089 | 0,4377 |
| 6 | RF-DETR-S | 0,7489 | 0,7335 | 0,7411 | 0,5887 |
| 7 | RT-DETR-L | 0,7242 | 0,7013 | 0,7126 | 0,5535 |

**Số đếm thô (để kiểm tra lại các tỉ lệ):**

| # | Model | Freeze | TP box | FP box | FN box | Ảnh vi phạm: đúng / bỏ sót | Ảnh không vi phạm: đúng / báo nhầm |
|---|---|---|---|---|---|---|---|
| 2 | YOLO26s | 0 | 3.830 | 1.633 | 1.386 | 650 / 120 | 645 / 380 |
| 3 | YOLO26s | 5 | 3.790 | 1.523 | 1.426 | 647 / 123 | 693 / 332 |
| 4 | YOLO26s | 11 | 3.641 | 1.356 | 1.575 | 597 / 173 | 707 / 318 |
| 5 | YOLO26s | 23 | 3.029 | 1.704 | 2.187 | 404 / 366 | 788 / 237 |
| 6 | RF-DETR-S | 0 | 3.826 | 1.283 | 1.390 | 663 / 107 | 697 / 328 |
| 7 | RT-DETR-L | 0 | 3.658 | 1.393 | 1.558 | 595 / 175 | 713 / 312 |

**Định nghĩa các chỉ số:**
- **Accuracy (ảnh)**: tỉ lệ ảnh test mà model đoán đúng *có / không có vi phạm PPE*. Một ảnh tính là có vi phạm khi có ít nhất một box `no_*`. Test có 770 ảnh vi phạm và 1.025 ảnh không vi phạm.
- **Precision, Recall, F1**: tính trên từng box. Một box đoán là đúng khi IoU ≥ 0,5 với box thật cùng lớp.
- **Ngưỡng conf**: ngưỡng confidence cho F1 cao nhất trên **val**, áp nguyên lên test.
- **Det. accuracy** = TP / (TP + FP + FN).
- **mAP**: pycocotools, maxDets 300. mAP không cần ngưỡng.

**Kết luận:**
0. **Baseline #1 (PPE_04 của anh Đạt)** đạt mAP@50 0,794 trên test **v1**. Cùng kiến trúc và cách train, trên test **v1.1** (không trùng cảnh) chỉ còn 0,580 (anh Đạt) hoặc 0,591 (#2, Ultralytics). Phần chênh là do tập test v1 có rò rỉ, không phải do model. Vì vậy các so sánh dưới đây lấy **#2** (cùng cấu hình với baseline, nhưng đo trên v1.1) làm mốc.
1. **Freeze không giúp.** Freeze 5 và 11 (#3, #4) xấp xỉ #2; với 1 seed, chênh lệch nhỏ như vậy không phân biệt được. Freeze 23 (#5) kém rõ ở mọi chỉ số: F1 −0,150, Accuracy −0,057, mAP@50 −0,152 so với #2.
2. **RF-DETR-S (#6) chính xác nhất**, đứng đầu ở mọi chỉ số trong #2–#7 (tính cả #8 thì chỉ thua Precision: 0,6690 so với 0,6713):
   - so với #2: mAP@50 +0,065, Accuracy +0,036, Precision +0,038, Recall +0,017, F1 +0,031, AUC-ROC +0,017; Log loss −0,053 (thấp hơn là tốt hơn);
   - đổi lại, chậm hơn khoảng 3,3 lần (52,6 ms so với 16,2 ms).
3. **RT-DETR-L (#7)** chỉ ngang #2 về độ chính xác mà chậm hơn khoảng 2,8 lần.
4. **Xử lý mất cân bằng (#8, #9) không có tác dụng rõ.** mAP@50 của #2, #8, #9 chỉ lệch nhau 0,006, CI đều chứa 0 (mục D.1). #8 có Accuracy cao hơn #2 (0,749 so với 0,721) nhưng AUC-ROC lại thấp hơn (0,831 so với 0,837), tức là chủ yếu khác ở điểm đặt ngưỡng (0,41 so với 0,35).
5. **Chỉ train 2 lớp nón:** mAP@50 ngang bản 12 lớp. Ở mức ảnh, YOLO26s 2 lớp kém hơn một chút, RF-DETR-S thì ngang (bảng 2, mục F).

**Nguồn số liệu (sinh lại được, không cần GPU):**
- `colab/results/compare/compare.md` (mAP): `python colab/compare_with_t4.py --out colab/results/compare`
- `colab/results/compare/pr_metrics.md` / `.json` (Accuracy, Precision, Recall, F1): `python colab/pr_metrics.py --data <PPE_Unified v1.1> --out colab/results/compare`
- `colab/results/compare/cls_metrics_extra.json` (#8, #9 và bảng 2): `python colab/cls_metrics_extra.py --data <PPE_Unified v1.1> --out colab/results/compare`. Script chấm lại cả #2–#7 và dừng nếu lệch với `colab/results/compare/cls_metrics.json`; lần chạy 26/12 khớp hoàn toàn.
- Kiểm tra trước khi tính: `colab/pr_check.py` chấm lại AP50 của cả 6 model từ file dự đoán, khớp `state.json`.

### ⭐ A. Thông số train THỰC TẾ của từng model

Mọi giá trị dưới đây lấy từ **log train thật** (`colab/results/<tag>.log`: dòng `engine/trainer:` của Ultralytics, dòng `optimizer:`, log RF-DETR), không lấy từ cấu hình mặc định. Script trích: `python colab/extract_settings.py`.

| Thông số | YOLO26s f0 | YOLO26s f5 | YOLO26s f11 | YOLO26s f23 | RF-DETR-S | RT-DETR-L |
|---|---|---|---|---|---|---|
| Kiến trúc | CNN | CNN | CNN | CNN | Transformer (DINOv2 backbone) | Transformer (HGNetv2 + decoder) |
| Trọng số khởi tạo | `yolo26s.pt` (COCO) | ← | ← | ← | `rf-detr-small.pth` (COCO) | `rtdetr-l.pt` (COCO) |
| Tham số (M) | 9,96 | 9,96 | 9,96 | 9,96 | 32,05 | 32,83 |
| **Freeze** | 0 (không) | 5 module đầu | 11 module (backbone) | 23 module (mọi thứ trừ head) | 0 | 0 |
| **% tham số được train** | 100% | 97,0% | 45,4% | 9,5% | 100% | 100% |
| Epoch tối đa / patience | 30 / 10 | 30 / 10 | 30 / 10 | 30 / 10 | 30 / 10 | 30 / 10 |
| **Epoch đã train** | 30 | 30 | 30 | 30 | 18 (dừng sớm) | 24 (dừng sớm) |
| **Epoch tốt nhất** (theo val) | 23 | 21 | 30 | 30 | 7 | 14 |
| Ảnh đầu vào | 640 | 640 | 640 | 640 | 640 | 640 |
| Batch | 16 | 16 | 16 | 16 | 8 × grad-accum 2 = **16** | **8** |
| **Optimizer** | AdamW (`auto`) | AdamW (`auto`) | AdamW (`auto`) | AdamW (`auto`) | AdamW | AdamW |
| **Learning rate thực tế** | **0,000625**¹ | 0,000625¹ | 0,000625¹ | 0,000625¹ | 1e-4 (decoder), 1,5e-4 (encoder)² | 1e-4 |
| LR cuối (lrf) / warmup | 0,01 / 3 epoch | ← | ← | ← | mặc định rfdetr 1.13.2 | 0,01 / 3 epoch |
| Weight decay | 0,0005 | 0,0005 | 0,0005 | 0,0005 | 1e-4 | 0,0005 |
| EMA trọng số | có | có | có | có | có (chọn checkpoint theo EMA) | có |
| Augmentation | mosaic 1,0 (tắt 10 epoch cuối), flip 0,5, scale 0,5, translate 0,1, HSV (0,015/0,7/0,4), randaugment, erasing 0,4; mixup 0, copy-paste 0 | ← | ← | ← | mặc định rfdetr 1.13.2 (không có mosaic) | giống YOLO26s |
| Loss | box 7,5 / cls 0,5 / dfl 1,5 | ← | ← | ← | mặc định rfdetr 1.13.2 | box 7,5 / cls 0,5 |
| Precision số | AMP (FP16) | ← | ← | ← | AMP | AMP |
| Seed / deterministic | 0 / có | ← | ← | ← | 0 / có | 0 / có |
| Chọn checkpoint | best fitness trên val (mAP50-95) | ← | ← | ← | best EMA mAP trên val | best fitness trên val |

¹ **Phát hiện quan trọng:** cấu hình ghi `lr0=0.01`, nhưng vì `optimizer=auto` nên Ultralytics **bỏ qua lr0** và tự chọn AdamW với lr = 0,000625 (log: `optimizer: AdamW(lr=0.000625, momentum=0.9)`). Vậy 4 run YOLO26s thực tế train với lr 0,000625, không phải 0,01.

² Log khi resume: `lr_encoder=0.00015, lr_vit_layer_decay=0.8, lr_component_decay=0.7, weight_decay=0.0001`.

**Những thông số KHÁC NHAU giữa các model**, tức các yếu tố có thể ảnh hưởng tới kết quả:

| So sánh | Khác nhau ở | Giống nhau |
|---|---|---|
| f0 / f5 / f11 / f23 (hướng 1) | **chỉ freeze** (% tham số được train) | mọi thông số còn lại, cùng dữ liệu, cùng seed |
| YOLO26s và RT-DETR-L | kiến trúc, số tham số (×3,3), **batch 16 → 8**, **lr 0,000625 → 1e-4** | augmentation, loss weights, dữ liệu, RFS |
| YOLO26s và RF-DETR-S | kiến trúc, số tham số (×3,2), **lr**, weight decay, **augmentation** (RF-DETR không có mosaic), cách chọn checkpoint (EMA) | batch hiệu dụng 16, ảnh 640, dữ liệu, RFS |

⇒ Hướng 1 là so sánh sạch: **chỉ một biến** thay đổi. Hướng 2 so sánh **cả gói** (kiến trúc + công thức train mặc định của từng framework). Chênh lệch của RF-DETR-S và RT-DETR-L không thể quy hết cho kiến trúc.

### ⭐ B. Dữ liệu train/test và xử lý mất cân bằng lớp (giống nhau cho cả 6 model)

| | Số ảnh | Số box | Ghi chú |
|---|---|---|---|
| **Train (gốc)** | **12.566** | **35.735** | 409 ảnh nền (không có box) |
| **Train sau RFS** (dữ liệu thực sự dùng để train) | **14.489** (+1.923 bản sao) | **42.555** | log mọi run: `v1.1: train 12566 (+1923 RFS copies)` |
| Val (chọn checkpoint, dừng sớm, chọn ngưỡng) | 3.590 | 10.226 | không RFS |
| **Test** (chấm điểm, chạy đúng 1 lần) | **1.795** | **5.216** | không RFS; 770 ảnh có vi phạm, 1.025 ảnh không |

**Cách xử lý mất cân bằng lớp (áp dụng y hệt cho cả 6 model):**

| Biện pháp | Có dùng? | Chi tiết |
|---|---|---|
| **Repeat-factor sampling (RFS)** trên train | ✅ **CÓ**, biện pháp duy nhất | Ngưỡng t = 0,15, tối đa 4 bản. Mỗi lớp có hệ số r_c = max(1, √(t / f_c)), với f_c là tỉ lệ ảnh train chứa lớp c. Mỗi ảnh lấy r = min(4, max r_c của các lớp trong ảnh); nếu r ≥ 1,5 thì nhân thành round(r) bản. Code: cell DATA của `ppe/benchmark/kaggle/make_t4_notebooks.py`, dùng chung cho cả 6 notebook |
| RFS trên val/test | ❌ không (cố ý) | `yolo2coco.split_files` báo lỗi nếu thấy bản sao `_rfs` ngoài train |
| Class-weighted loss / focal loss riêng | ❌ không (trong 6 model chính) | Ultralytics `cls_pw=0` (tắt). RF-DETR dùng loss mặc định. **Ablation ở mục D.1:** RFS không có tác dụng đo được; `cls_pw=0,5` +0,5 điểm, chưa có ý nghĩa thống kê |
| Thu thêm dữ liệu cho lớp hiếm | ❌ không | |
| Ngưỡng riêng theo lớp | ❌ không | Một ngưỡng chung cho mọi lớp (chọn theo F1 trên val) |

**Tác dụng thực tế của RFS trên train.** Tính lại đúng thuật toán trên nhãn train, ra đúng +1.923 ảnh như trong log. Script: `python colab/rfs_effect.py`.

| Lớp | Box train gốc | Box sau RFS | Hệ số nhân | Box test |
|---|---|---|---|---|
| helmet | 11.058 | 12.268 | ×1,11 | 1.974 |
| no_helmet | 5.775 | 5.926 | ×1,03 | 828 |
| vest | 1.964 | 2.542 | ×1,29 | 360 |
| no_vest | 768 | 1.538 | ×2,00 | 151 |
| gloves | 3.681 | 3.895 | ×1,06 | 412 |
| no_gloves | 4.547 | 4.842 | ×1,06 | 407 |
| goggles | 2.515 | 2.969 | ×1,18 | 455 |
| no_goggles | 2.867 | 3.403 | ×1,19 | 267 |
| boots | 779 | 1.558 | ×2,00 | 107 |
| **no_boots** | **26** | **104** | ×4,00 (chạm trần) | **4** |
| mask | 828 | 1.656 | ×2,00 | 119 |
| no_mask | 927 | 1.854 | ×2,00 | 132 |
| **Tổng** | **35.735** | **42.555** | ×1,19 | **5.216** |

- **Số ảnh chứa lớp hiếm.** Lớp hiếm ở đây là 5 lớp có r_c ≥ 1,5, tức là lớp được RFS nhân bản: no_vest, boots, no_boots, mask, no_mask. Có **1.895 / 12.566 ảnh train (15,1%)** chứa ít nhất 1 lớp hiếm. Ảnh có no_boots được thêm 3 bản sao, các ảnh lớp hiếm khác được thêm 1 bản, nên 1.895 + 2 × 14 = 1.923 bản sao, khớp log. Số ảnh từng lớp (cột `img` → `img_rfs` trong `colab/results/compare/rfs_effect.json`): no_vest 419 → 840, boots 359 → 718, no_boots 14 → 56, mask 338 → 676, no_mask 809 → 1.618. vest (r_c 1,26) và gloves (r_c 1,07) có tần suất ảnh < 15% nhưng r < 1,5 nên không được nhân bản.
- Tỉ lệ lớp nhiều nhất / ít nhất giảm từ **425 : 1 xuống 118 : 1**, nhưng vẫn rất lệch.
- `no_boots` chỉ có 26 box gốc (14 ảnh). Nhân 4 lần vẫn quá ít, nên **mọi model đều có AP ≈ 0** ở lớp này.
- `goggles` và `no_gloves` không được RFS nhân nhiều (×1,06–1,18) vì đã có tần suất ảnh ≥ 15%. Tuy vậy recall của chúng vẫn thấp, tức là vấn đề nằm ở độ khó của lớp hoặc ở nhãn, không phải ở số lượng.

**Tỉ lệ nguồn ảnh trong từng split** (chi tiết: `colab/DATASET_REPORT.md`):

| Nguồn | Train | Val | Test |
|---|---|---|---|
| A (công trường, mũ bảo hộ) | 21,6% | 31,2% | 19,1% |
| B (ảnh khó, vest/boots) | 13,2% | 18,7% | 18,9% |
| C (nhà máy, cận cảnh) | 65,2% | 50,1% | 62,1% |

Tỉ lệ lệch vì split chia theo nhóm ảnh gần trùng (nhóm lớn nhất 1.910 ảnh phải đi nguyên khối). Mọi model dùng chung một tập test nên so sánh vẫn công bằng.

### ⭐ C. Xử lý dữ liệu: ảnh trùng và chống rò rỉ test (✅ ĐÃ CHỐT 20/12/2026, áp dụng cho #2–#7)

**C.1 Các bước xử lý** (theo thứ tự trong pipeline):

| # | Bước | Ai làm | Cách làm | Kiểm chứng |
|---|---|---|---|---|
| 1 | Sửa nhãn | Tác giả dataset (`ERRATA.md`, `FIXES.csv`) | Sửa 6 lỗi nhãn: cắt box tràn ra ngoài ảnh; bỏ box trùng mâu thuẫn (helmet và no_helmet trên cùng một đầu) | Đã áp dụng ở cả `v1fix/` và `v1.1/` |
| 2 | **Gom ảnh trùng thành nhóm, mỗi nhóm nằm trọn trong một split** | Tác giả dataset (split v1.1) | Nhóm liên thông theo ba mức: (1) cùng ID hoặc cùng MD5; (2a) DINOv2 cos ≥ 0,98 hoặc pHash = 0; (2b) frame video lệch ≤ 2. Chia 70/20/10 theo nhóm. Không xoá ảnh trùng: mọi bản trùng phải ở chung một split | Mình kiểm lại `manifest_v1.1.csv`: **0** file, **0** `source_image_id`, **0** `group_v11` nằm ở hai split |
| 3 | Bỏ split cũ v1 | Mình | Mọi kết quả chính (#2–#7) dùng v1.1. v1 / v1fix chỉ dùng để đối chứng | Notebook tự kiểm tra số ảnh/box từng split (cell CHECK): test v1.1 = 1.795 / 5.216 |
| 4 | Cân bằng lớp **sau khi** đã chia | Mình (pipeline T4) | RFS chỉ nhân bản ảnh **train**; val/test copy nguyên, không augment | `yolo2coco.split_files` báo lỗi nếu thấy bản `_rfs` ngoài train |
| 5 | Chọn model không nhìn test | Mình | Early stopping, `best.pt`, ngưỡng confidence: chọn trên **val**. Test chạy **đúng 1 lần** sau khi đã chốt checkpoint | Code train chỉ đọc train và val |
| 6 | **Kiểm tra độc lập trên pixel** | Mình (Colab T4, 20/12 23:20) | So **toàn bộ** 1.795 ảnh test với 16.156 ảnh train + val (khoảng 29 triệu cặp) bằng MD5, pHash (cả ảnh gốc lẫn ảnh lật) và DINOv2-small (cosine). Đối chứng bằng split v1, vốn đã biết là rò rỉ. Xem bằng mắt các cặp gần nhất | `colab/make_leak_check_notebook.py`, `colab/leak_check_run.sh` → `colab/results/leak_check/` |

**C.2 Kết quả kiểm tra pixel (bước 6):**

| Số ảnh test có ảnh train/val gần nhất vượt ngưỡng | **v1.1** (dùng cho #2–#7) | v1 (đối chứng rò rỉ) |
|---|---|---|
| MD5 trùng y hệt | **0** | 0 |
| pHash = 0 (giống hệt sau khi nén lại hoặc lật) | **0** | 233 |
| pHash ≤ 4 | 146 | 749 |
| DINOv2 cos ≥ 0,98 (gần như cùng ảnh) | **3** (5 cặp) | 180 (6.468 cặp) |
| DINOv2 cos ≥ 0,95 | 82 | 467 |
| Trung vị cos của ảnh train gần nhất | 0,81 | 0,91 |

**C.3 Kết luận (chốt):**
- **Split v1.1 sạch:**
  - 0 ảnh trùng y hệt.
  - 0 ảnh giống hệt sau khi nén lại hoặc lật.
  - Chỉ **1 cặp gần như cùng ảnh**: `a_005194` (test) ↔ `a_001402` (train). Đây là 1 / 1.795 ảnh (0,06%), ảnh hưởng tới mAP không đáng kể.
- **Cách kiểm tra đủ nhạy:** trên v1 nó bắt được 233 ảnh trùng pHash và 6.468 cặp ở cos ≥ 0,98, khớp `ERRATA.md` (khoảng 6.000 cặp). Do đó kết quả gần 0 trên v1.1 là đáng tin.
- **Kết quả #2–#7 không bị thổi phồng bởi rò rỉ**, dùng được làm kết quả chính.
- **Hạn chế còn lại (ghi trong báo cáo):**
  - Khoảng 80 ảnh test nguồn C là cùng camera CCTV cố định nhưng khác thời điểm, khác người (cos 0,95–0,98). Split chưa tách theo camera, nên test vẫn có cảnh nền đã thấy lúc train. Đây là trùng cảnh, không phải trùng ảnh.
  - Embedding DINOv2 tóm cả ảnh thành 1 vector, nên có thể bỏ sót ảnh crop sâu. Chưa chạy ghép đặc trưng cục bộ (SIFT / LoFTR).
- **Không xử lý thêm dữ liệu:** không xoá ảnh, không chia lại split, để giữ nguyên tập test chung với anh Đạt (con số 0,580 của anh Đạt trên v1.1).

### ⭐ D. Kiểm toán dữ liệu và độ tin cậy kết quả (việc 1–9, 20–21/12/2026)

Cách chạy:
- **Dữ liệu:** nhãn, manifest và kích thước ảnh của v1.1 lấy về bằng job Colab `colab/make_data_audit_notebook.py`.
- **Phân tích:** chạy trên máy bằng `python colab/data_audit.py`, kết quả ở `colab/results/data_audit/audit.json`.
- **Kiểm chứng:** mAP@50 tự tính **khớp đúng pycocotools ở cả 6 model** (0,5665 / 0,5638 / 0,5551 / 0,4145 / 0,6315 / 0,5734). Đây cũng là bước chấm lại độc lập bảng chính từ nhãn gốc.

**D.1 (việc 1, 2) Ablation xử lý mất cân bằng:** ✅ xong 21/12 02:46 (giờ VN).
- **Cách chạy:** YOLO26s, cùng thông số với #2, train đủ 30 epoch trên Colab T4. d2 resume từ epoch 25 sau khi mất VM; class weights vẫn được áp lại sau khi resume.
- **Không chạy copy-paste augmentation:** Ultralytics chỉ copy-paste khi nhãn có segment. Dataset chỉ có bounding box nên tham số này không có tác dụng (`ultralytics/data/augment.py:1713`).
- **Không dùng E5 có sẵn:** E5 của anh Đạt (RFS on/off) chạy trên v1 với 15 epoch và không lưu output.

| Run | Xử lý mất cân bằng | mAP@50 test (CI 95%) | boots | mask | no_mask | no_vest | no_boots |
|---|---|---|---|---|---|---|---|
| `d1_yolo26s_norfs` | **không gì cả** | 0,5653 [0,548; 0,586] | 0,798 | 0,872 | 0,754 | 0,372 | 0 |
| #2 `h1_yolo26s_f0` | RFS (t 0,15, cap 4) | 0,5665 [0,550; 0,589] | 0,791 | 0,889 | 0,780 | 0,352 | 0 |
| `d2_yolo26s_clspw` | RFS + class-weighted loss `cls_pw=0,5` (no_boots ×3,87) | 0,5717 [0,554; 0,594] | 0,815 | **0,922** | 0,779 | 0,373 | 0 |

| Chênh lệch ghép cặp (bootstrap 1.000 lần) | Δ mAP@50 | CI 95% |
|---|---|---|
| RFS − không RFS | +0,001 | [−0,009; +0,011] |
| RFS + cls_pw − chỉ RFS | +0,005 | [−0,005; +0,015] |

**Kết luận:**
- **RFS không cải thiện đo được** so với không xử lý gì, cả mAP chung lẫn AP class hiếm.
- **Class-weighted loss nhích lên +0,5 điểm**, nhưng **chưa có ý nghĩa thống kê**. Trung bình AP của 4 class hiếm đo được tăng từ 0,703 lên 0,722, chủ yếu ở mask.
- **no_boots vẫn bằng 0 ở cả 3 cách**, vì chỉ có 14 ảnh train và 4 box test.
- **Mất cân bằng số lượng không phải nút thắt chính.** Lỗi tập trung ở định nghĩa nhãn và vật nhỏ (mục D.4, D.5, E).
- **Chọn cho báo cáo:** giữ RFS như protocol gốc để so được với anh Đạt, và ghi rõ RFS không có tác dụng đo được trên v1.1. Có thể dùng `cls_pw=0,5` cho bản triển khai vì không tốn thêm chi phí.

**D.2 (việc 3) Khoảng tin cậy 95%:** bootstrap theo ảnh test, 1.000 lần. Các model dùng chung các mẫu bootstrap, nên chênh lệch giữa hai model là chênh lệch ghép cặp. Class vắng trong một mẫu lấy AP đo trên toàn tập test, để mọi mẫu đều tính trung bình 12 class.

| Model | mAP@50 | CI 95% |
|---|---|---|
| YOLO26s f0 | 0,5665 | [0,550; 0,589] |
| YOLO26s f5 | 0,5638 | [0,546; 0,587] |
| YOLO26s f11 | 0,5551 | [0,539; 0,577] |
| YOLO26s f23 | 0,4145 | [0,399; 0,436] |
| **RF-DETR-S** | **0,6315** | **[0,615; 0,652]** |
| RT-DETR-L | 0,5734 | [0,557; 0,594] |

| Chênh lệch ghép cặp | Δ mAP@50 | CI 95% | Kết luận |
|---|---|---|---|
| RF-DETR-S − YOLO26s f0 | **+0,065** | [+0,051; +0,077] | **có ý nghĩa** (0/1.000 mẫu ≤ 0) |
| RF-DETR-S − RT-DETR-L | **+0,058** | [+0,045; +0,071] | **có ý nghĩa** |
| RT-DETR-L − YOLO26s f0 | +0,007 | [−0,006; +0,019] | không phân biệt được |
| YOLO26s f5 − f0 | −0,003 | [−0,014; +0,010] | không phân biệt được |
| YOLO26s f11 − f0 | −0,011 | [−0,025; +0,001] | gần ngưỡng, chưa kết luận được |

Class hiếm (AP@50, CI 95%; YOLO f0 / RF-DETR):
- **no_boots:** 4 box test (3 ảnh), AP = 0 / 0 → **không đánh giá được**.
- **boots:** 107 box; 0,79 [0,67; 0,88] / 0,83 [0,69; 0,91].
- **mask:** 119 box; 0,89 / 0,90.
- **no_mask:** 132 box; 0,78 / 0,77.
- **no_vest:** 151 box; 0,35 [0,27; 0,45] / **0,54 [0,44; 0,64]**.

**D.3 (việc 4) AP@50 theo nguồn ảnh** (test: A 342 ảnh / 1.388 box · B 339 / 1.430 · C 1.114 / 2.398):

| Model | Nguồn A | Nguồn B | Nguồn C |
|---|---|---|---|
| YOLO26s f0 | 0,948 | 0,449 | 0,611 |
| YOLO26s f5 | 0,956 | 0,439 | 0,586 |
| YOLO26s f11 | 0,953 | 0,437 | 0,595 |
| YOLO26s f23 | 0,911 | 0,342 | 0,431 |
| **RF-DETR-S** | **0,976** | **0,483** | **0,691** |
| RT-DETR-L | 0,958 | 0,452 | 0,641 |

- **RF-DETR dẫn đầu ở cả 3 nguồn.** Lợi thế không đến riêng từ nguồn C (cảnh CCTV lặp lại), nên mối lo về khoảng 80 ảnh test cùng camera ở mục C không làm đổi kết luận.
- **Nguồn A dễ, nguồn B khó nhất.** Ở nguồn B: gloves 0,08–0,24, no_gloves ≈ 0,00–0,05.
- **goggles ở nguồn C:** YOLO f0 chỉ đạt **0,025**, RF-DETR đạt 0,542. Đây là chỗ hai model khác nhau nhiều nhất.

**D.4 (việc 5) Rà nhãn bằng mắt** (`colab/results/data_audit/label_audit.html`, 48 crop ngẫu nhiên mỗi class):
- **goggles:**
  - **Định nghĩa không nhất quán giữa các nguồn.** Nguồn B gán `goggles` cho cả **kính râm và kính cận thường**.
  - **Ảnh khó.** Nguồn C (CCTV `c_kp*`) có nhiều mặt người rất tối và mờ, khó thấy có kính hay không.
  - **Box rộng bất thường.** Một số box goggles trùm cả mặt hoặc khẩu trang.
- **no_gloves:**
  - **Box thường trùm cả cẳng tay hoặc cánh tay** (box dài, ảnh CCTV mờ), không chỉ bàn tay.
  - Cách vẽ box này khác hẳn kiểu box nhỏ quanh bàn tay của gloves. Đây là lý do hợp lý cho AP thấp của no_gloves.
- **Kết luận:** recall thấp của goggles / no_gloves chủ yếu do **định nghĩa nhãn và chất lượng ảnh**, không do thiếu dữ liệu. Đây là hạn chế của dataset, không sửa trong phạm vi thực nghiệm.
- Mới xem mẫu ngẫu nhiên (48 crop mỗi class), chưa đếm tỉ lệ lỗi.

**D.5 (việc 6) Kích thước box** (cạnh √(w·h) sau khi resize cạnh dài về 640):

| Class | Trung vị cạnh (px) | % box < 32 px |
|---|---|---|
| no_goggles | 35 | **43%** |
| no_mask | 52 | **34%** |
| goggles | 35 | **19%** |
| no_helmet / helmet | 55 / 65 | 10% / 9% |
| các class khác | 72–162 | ≤ 4% |

- **Recall theo kích thước** (ở ngưỡng chọn trên val):
  - Box 16–32 px: YOLO f0 0,56 · RF-DETR 0,56 · RT-DETR 0,49.
  - Box ≥ 96 px: khoảng 0,80–0,83.
- **Nhận xét:** goggles, no_goggles, no_mask là vật nhỏ, và imgsz 640 làm mất chi tiết. Hướng cải thiện là train ở 960–1280 hoặc chia ảnh thành ô (tiling). Chưa chạy hướng này.

**D.6 (việc 7) Lệch 1 box: đã giải thích.**
- **Nguyên nhân:** cột `n_boxes` trong manifest được đếm **trước** khi áp `FIXES.csv`.
- **Hai box đã bị xoá:** bước sửa nhãn xoá 1 box mâu thuẫn ở train (`a_002686`: 8 → 7 box) và 1 box ở val (`a_003385`: 6 → 5 box).
- **Kết quả:** manifest ghi 35.736 / 10.227, còn file nhãn thực có 35.735 / 10.226. Model đọc đúng số của file nhãn.
- **Test khớp đúng** 5.216. Không có box suy biến (degenerate) nào.
- **Ngoài ra:** train có 1 dòng nhãn trùng lặp, Ultralytics tự bỏ khi đọc.
- Không ảnh hưởng tới kết quả.

**D.7 (việc 8) Đếm trực tiếp ảnh class hiếm từ file nhãn:** **1.895** ảnh train chứa ít nhất 1 class hiếm. RFS tính lại ra **1.923** bản sao. Cả hai khớp số suy ra trước đó và khớp log train.

**D.8 (việc 9) Ngoài miền:** không chạy được.
- Repo không có dữ liệu SH17 (`E3_CrossDataset_SH17.ipynb` cần upload riêng; giấy phép CC-BY-NC-SA).
- Số đo duy nhất là E3 của anh Đạt: PPE_04 trên SH17 đạt mAP@50 **0,172**, giảm 70–88 điểm.
- **Đây là hạn chế lớn nhất khi triển khai:** cần fine-tune trên ảnh camera nhà máy thật.

### ⭐ E. Phân tích False Negative giữa các model: có nên Ensemble không? (21/12/2026)

**Câu hỏi:** nếu hai model bỏ sót những đối tượng khác nhau thì có cơ sở xây Ensemble; nếu bỏ sót gần như cùng đối tượng thì cần đổi hướng.

**Cách làm:**
- Script `python colab/fn_overlap.py` → `colab/results/data_audit/fn_overlap.json`.
- Tập test v1.1: 5.216 box.
- Mỗi model dùng ngưỡng confidence riêng, chọn theo F1 trên **val** (YOLO f0 0,35 · RF-DETR 0,48 · RT-DETR 0,60).
- Một box tính là được phát hiện khi có box dự đoán cùng class, IoU ≥ 0,5.

**E.1 Chồng lấn FN ở ngưỡng vận hành:**

| Cặp | FN A / FN B | **Cả hai cùng sót** | Chỉ A sót | Chỉ B sót | Jaccard FN | Cả hai sót **nếu sai độc lập** | Recall tốt nhất 1 model → recall hợp (trần ensemble) |
|---|---|---|---|---|---|---|---|
| YOLO f0 / RF-DETR | 1.386 / 1.390 | **1.177** | 209 | 213 | **0,74** | 369 | 0,734 → 0,774 |
| YOLO f0 / RT-DETR | 1.386 / 1.558 | 1.224 | 162 | 334 | 0,71 | 414 | 0,734 → 0,765 |
| RF-DETR / RT-DETR | 1.390 / 1.558 | 1.217 | 173 | 341 | 0,70 | 415 | 0,734 → 0,767 |

- **Lỗi trùng nhau gần như hoàn toàn.**
  - 85% số box YOLO bỏ sót cũng bị RF-DETR bỏ sót.
  - Số box cả hai cùng sót (1.177) **gấp 3,2 lần** mức kỳ vọng nếu hai model sai độc lập (369).
- **Trần của ensemble thấp.** Dù gộp hoàn hảo, recall cũng chỉ tăng thêm khoảng 4 điểm.
- **Xét ở mọi mức confidence** (không dùng ngưỡng):
  - RF-DETR chỉ bỏ sót 110 box; YOLO bỏ sót 827.
  - Cả hai cùng bỏ sót 83 box, nghĩa là YOLO chỉ tìm thêm được 27 box mà RF-DETR không thấy.
- **FN chung tập trung ở vài class** (số box cả hai cùng sót / tổng box của class):

  | Class | Cả hai cùng sót / tổng |
  |---|---|
  | goggles | **434 / 455** |
  | no_gloves | 251 / 407 |
  | no_goggles | 141 / 267 |
  | helmet | 94 / 1.974 |
  | gloves | 84 / 412 |

  Đúng các class đã thấy có vấn đề nhãn và vật nhỏ ở mục D.4 và D.5.

**E.2 Thử Ensemble thật** (WBF RF-DETR + YOLO f0; tham số chọn trên **val**, áp 1 lần lên test; chấm bằng pycocotools):

| Cấu hình | mAP@50 val | mAP@50 test |
|---|---|---|
| RF-DETR-S đơn | 0,7266 | 0,6315 |
| WBF, trung bình điểm (mặc định), trọng số 2:1, IoU 0,7 | 0,6823 | 0,5938 (**−3,8 điểm**) |
| WBF, lấy điểm `max` (tốt nhất trên val) | 0,7304 | **0,6339 (+0,24 điểm)** |
| WBF RF-DETR + RT-DETR (tốt nhất trên val) | 0,5293 | 0,4761 (−15,5 điểm) |

- **Ensemble tốt nhất chỉ hơn +0,24 điểm mAP@50.**
  - Mức tăng này chưa kiểm định, nhưng nhỏ hơn nhiều so với độ rộng khoảng tin cậy ở mục D.2.
  - Đổi lại, latency gần 1,3 lần (52,6 + 16,2 ms/ảnh so với 52,6 ms/ảnh).
- **Gộp theo trung bình điểm làm giảm mAP** vì hai họ model hiệu chỉnh confidence khác nhau.

**E.3 Nguyên nhân FN chung:** ngưỡng chung cắt mất các box có confidence thấp. Recall theo ngưỡng:

| Model | goggles @0,001 | goggles @0,1 | goggles @ngưỡng | no_goggles @0,001 | no_goggles @ngưỡng |
|---|---|---|---|---|---|
| YOLO f0 | 0,108 | 0,077 | 0,035 | 0,876 | 0,401 |
| RF-DETR | **1,000** | 0,363 | **0,024** | 0,944 | 0,401 |
| RT-DETR | 0,987 | 0,387 | 0,064 | 0,944 | 0,322 |

- Hai model DETR **có tìm thấy gần như mọi box goggles**, nhưng cho confidence thấp, nên ngưỡng chung loại gần hết.
- **Thử ngưỡng riêng cho từng class** (chọn theo F1 của class trên val, áp lên test) với RF-DETR:
  - F1 không đổi (0,7408 so với 0,7411).
  - Recall tăng **+3,2 điểm** (0,734 → 0,766), đổi lại precision giảm (0,749 → 0,717).
  - Recall goggles tăng 0,024 → 0,262.
  - File kết quả: `colab/results/data_audit/perclass_threshold.json` (`colab/perclass_threshold.py`); WBF `max`: `colab/wbf_conf_types.py`.

**E.4 Kết luận: không xây Ensemble, đổi hướng nghiên cứu.**
- Các model bỏ sót **gần như cùng những đối tượng**. Đó là đối tượng khó do dữ liệu (định nghĩa nhãn goggles / no_gloves không nhất quán, vật nhỏ dưới 32 px), không phải do kiến trúc.
- Ensemble tăng latency gần 1,3 lần mà chỉ được +0,24 điểm. Thêm model cùng loại sẽ không giải quyết được.
- **Hướng đề xuất, theo thứ tự chi phí:**
  1. **Ngưỡng theo class / theo mục tiêu vận hành:** không cần train lại. Với bài toán giám sát an toàn, nên ưu tiên recall của class vi phạm (`no_*`).
  2. **Chuẩn hoá nhãn goggles / no_gloves:** định nghĩa thống nhất, gán lại kính râm và kính cận thường, vẽ box no_gloves quanh bàn tay.
  3. **Độ phân giải cao hơn hoặc chia ảnh thành ô (tiling)** cho goggles, no_goggles, no_mask (19–43% box < 32 px).
  4. **Dữ liệu camera nhà máy thật** (mục D.8).

### ⭐ F. Hướng 2 lớp: chỉ train helmet / no_helmet (24–25/12/2026)

**Câu hỏi:** nhà máy chỉ cần nón, vậy bỏ 10 lớp thừa có làm model bắt nón tốt hơn không?

**F.1 Thiết lập**
- **Chỉ nhãn thay đổi.** Ảnh train (12.566 + 1.923 bản sao RFS), siêu tham số, seed 0, thư viện và bộ chấm giữ nguyên như bản 12 lớp. Box của 10 lớp kia bị bỏ, ảnh vẫn giữ làm nền.
- **Test:** 2.802 box nón (1.974 helmet, 828 no_helmet) trong 901 / 1.795 ảnh.
- **Chỉ so AP của đúng 2 lớp nón.** mAP nhảy từ khoảng 0,57 lên 0,90 khi bỏ lớp là do phép trung bình không còn các lớp khó, **không phải model tốt lên**.
- **Luật đặt trước khi có kết quả** (Δ = 2 lớp − 12 lớp, trung bình cặp nón): ≥ +0,02 thì 2 lớp tốt hơn; trong ±0,01 thì ngang nhau; ≤ −0,02 thì 12 lớp tốt hơn; còn lại cần thêm seed.

**F.2 Kết quả** (AP50 test, pycocotools, 1 seed)

| Run | Số lớp | helmet | no_helmet | Trung bình cặp | Δ | Kết luận |
|---|---|---|---|---|---|---|
| `h1_yolo26s_f0` | 12 | 0,9036 | 0,8956 | 0,8996 | | |
| `h3_yolo26s_2cls` | 2 | 0,9096 | 0,8848 | 0,8972 | **−0,0024** | ngang nhau |
| `h2_rfdetr-s` | 12 | 0,9130 | 0,9138 | **0,9134** | | |
| `h3_rfdetr-s_2cls` | 2 | 0,9120 | 0,9076 | 0,9098 | **−0,0036** | ngang nhau |
| `h2_rtdetr-l` (tham khảo) | 12 | 0,9001 | 0,8820 | 0,8911 | | không chạy bản 2 lớp |

| Thông tin run 2 lớp | YOLO26s | RF-DETR-S |
|---|---|---|
| Epoch | 30/30, tốt nhất epoch 30 | dừng sớm sau epoch 15, tốt nhất epoch 5 |
| mAP50-95 test (2 lớp) | 0,4656 | 0,4665 |
| AP50 val (2 lớp) | 0,9263 | 0,9570 |
| Tham số (M) | 9,95 | 32,02 |
| Latency b1 (ms/ảnh, T4) | 15,64 | 40,81 |
| Train (phút) | 146,0 | ≥ 207,9 (chỉ phiên Colab cuối) |

**F.3 Khoảng tin cậy 95%** (bootstrap ghép cặp 1.000 lần theo ảnh test)

| So sánh | Δ trung bình cặp | Δ `no_helmet` |
|---|---|---|
| YOLO26s: 2 lớp − 12 lớp | −0,002 [−0,015; +0,009] | −0,011 [−0,034; +0,009] |
| RF-DETR-S: 2 lớp − 12 lớp | −0,004 [−0,012; +0,004] | −0,006 [−0,019; +0,004] |
| 2 lớp: RF-DETR-S − YOLO26s | **+0,013 [+0,001; +0,027]** | **+0,023 [+0,000; +0,047]** |
| 12 lớp: RF-DETR-S − YOLO26s | **+0,014 [+0,005; +0,024]** | **+0,018 [+0,005; +0,032]** |

**Mức ảnh: phát hiện ảnh có người không đội nón** (188 / 1.795 ảnh test; tính 26/12; ngưỡng chọn trên val; bootstrap 1.000 lần, giữ nguyên ngưỡng)

| So sánh [CI 95%] | Accuracy | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| YOLO26s: 2 lớp − 12 lớp | −0,006 [−0,012; −0,001] | −0,043 [−0,082; −0,006] | −0,026 [−0,050; −0,005] | −0,014 [−0,025; −0,005] |
| RF-DETR-S: 2 lớp − 12 lớp | −0,002 [−0,009; +0,004] | +0,000 [−0,034; +0,037] | −0,006 [−0,028; +0,016] | +0,006 [+0,003; +0,010] |
| 2 lớp: RF-DETR-S − YOLO26s | +0,006 [−0,002; +0,013] | +0,064 [+0,024; +0,111] | +0,030 [+0,002; +0,056] | +0,025 [+0,014; +0,038] |

- **YOLO26s 2 lớp kém bản 12 lớp một chút** ở Accuracy, Recall, F1 và AUC-ROC, CI không chứa 0. Cụ thể: bỏ sót 27 ảnh vi phạm thay vì 19.
- **RF-DETR-S:** Accuracy, Recall, F1 không phân biệt được; AUC-ROC của bản 2 lớp cao hơn rất ít.
- **Đây là chỉ số phụ, tính sau khi đã có kết quả AP50**, xem nhiều chỉ số cùng lúc và chỉ có 1 seed. Kết luận chính vẫn theo luật AP50 đặt trước (ngang nhau). Muốn chắc YOLO26s 2 lớp có kém thật không thì phải chạy thêm seed.

**F.4 Kết luận**
- **Bỏ 10 lớp thừa không làm model bắt nón tốt hơn**, đúng ở cả hai kiến trúc. Kết quả YOLO26s khớp với Hải (nhánh `haimodel`: 0,8999 → 0,9058, Δ +0,006, bộ chấm Ultralytics).
- **Lý do để chọn 2 lớp là gọn và đúng nhu cầu nhà máy, không phải chính xác hơn.** Với YOLO26s, bản 12 lớp bắt được nhiều ảnh vi phạm hơn một chút (169 so với 161 trên 188).
- **RF-DETR-S hơn YOLO26s một chút ở lớp nón** (khoảng +0,013), nhưng chậm hơn khoảng 2,6–3,3 lần.
- **Thiết bị biên:** YOLO26s; ưu tiên không bỏ sót thì giữ bản 12 lớp và chỉ dùng đầu ra nón, vì tốc độ hai bản như nhau. **Có GPU và ưu tiên bắt `no_helmet`:** RF-DETR-S (bản 2 lớp hay 12 lớp đều được).
- **Hạn chế:** 1 seed (CI chỉ đo độ bất định của tập test); nhiều ảnh nghi thiếu nhãn nón (theo Hải: 520 / 1.795 ảnh test); chưa thử trên ảnh camera nhà máy.
- **Không dùng số của run `smoke_*`** (AP 0,95–0,98): chỉ chạy 2 epoch trên 10% ảnh dễ để thử pipeline.

## 1. Mục tiêu (yêu cầu của thầy)

Fine-tune lại model theo 2 hướng rồi so sánh trong **một bảng gộp**, trên cùng tập test PPE-Unified **v1.1**
(1.795 ảnh, 5.216 box), cùng một cách chấm (**pycocotools**):

1. **Freeze layer YOLO26s:** freeze 0 (baseline), 5, 11, 23.
2. **Model Transformer:** RT-DETR-L và RF-DETR-S (2026), so với YOLO26s (CNN).

## 2. Trạng thái tổng

| # | Run | Dòng trong bảng | Trạng thái | Epoch đã train | Nền tảng |
|---|---|---|---|---|---|
| 1 | `h1_yolo26s_f0` | Baseline | ✅ XONG 19/12 21:35 | 30/30 (tốt nhất: epoch 23) | Colab |
| 2 | `h1_yolo26s_f5` | Hướng 1 | ✅ XONG 19/12 20:55 | 30/30 | Colab |
| 3 | `h1_yolo26s_f11` | Hướng 1 | ✅ XONG 20/12 19:21 | 30/30 | Colab (chạy qua nhiều phiên) |
| 4 | `h1_yolo26s_f23` | Hướng 1 | ✅ XONG 19/12 20:43 | 30/30 | Colab |
| 5 | `h2_rtdetr-l` | Hướng 2 | ✅ XONG 20/12 20:01 | 24/30, **dừng sớm** (tốt nhất: epoch 14) | Colab (chạy qua nhiều phiên) |
| 6 | `h2_rfdetr-s` | Hướng 2 | ✅ XONG 20/12 20:01 | 18/30 (epoch 0–17), **dừng sớm** (tốt nhất theo mAP50-95: epoch 7) | Colab (chạy qua nhiều phiên) |
| 7 | `leak_check` | Mục C | ✅ XONG 20/12 23:20 | không train (kiểm tra trùng ảnh, khoảng 7 phút) | Colab T4, tài khoản 2 |
| 8 | `data_audit` | Mục D | ✅ XONG 20/12 23:47 | không train (lấy nhãn về máy + gallery rà nhãn) | Colab, tài khoản 5 (lần 1 ở tài khoản 1 mất VM) |
| 9 | `d1_yolo26s_norfs` | Mục D.1 (ablation) | ✅ XONG 21/12 02:06 | 30/30 (tốt nhất: epoch 28) | Colab, tài khoản 4 |
| 10 | `d2_yolo26s_clspw` | Mục D.1 (ablation) | ✅ XONG 21/12 02:46 | 30/30 (tốt nhất: epoch 22), resume từ epoch 25 | Colab, tài khoản 3 → 5 |
| 11 | `h3_yolo26s_2cls` | Mục F (2 lớp) | ✅ XONG 25/12 | 30/30 (tốt nhất: epoch 30) | Colab |
| 12 | `h3_rfdetr-s_2cls` | Mục F (2 lớp) | ✅ XONG 25/12 23:02 | **dừng sớm** sau epoch 15 (tốt nhất: epoch 5) | Colab, tài khoản 1 → 2 |

- Dừng sớm là hành vi đúng thiết kế: patience 10, tức 10 epoch liền val mAP không cải thiện thì dừng.
- Mọi run được chấm bằng checkpoint **tốt nhất trên val**, không phải epoch cuối.
- **Tổng thời gian đồng hồ (6 run chính):** 19/12 18:40 → 20/12 20:04 (khoảng 25,5 h), trong đó khoảng 15 h chờ Colab hồi quota GPU.

### 2.1 ✅ Kiểm tra trùng ảnh test ↔ train + val trên pixel (xong 20/12 23:20)

Đã chốt. Toàn bộ quy trình, kết quả và kết luận ở **mục ⭐ C** (ngay trên mục 1).

## 3. KẾT QUẢ CUỐI

> Nguồn: `colab/results/compare/compare.md` và `compare.json`, sinh lại bằng `python colab/compare_with_t4.py --out colab/results/compare`.
>
> | Điều kiện | Giá trị |
> |---|---|
> | Tập test | PPE-Unified **v1.1**, 1.795 ảnh, 5.216 box, 12 lớp |
> | Phần cứng | GPU Tesla T4 (Colab) |
> | Seed | 0 |
> | Thư viện | ultralytics 8.4.249, rfdetr 1.13.2, torch 2.14.1+cu130 |

### 3.1 Bảng gộp (cùng một evaluator: pycocotools, maxDets 300)

| Hướng | Model | Freeze | % tham số train | **mAP50** | **mAP50-95** | **Precision** | **Recall** | **F1** | **Accuracy (ảnh)** | Latency b1 (ms) | Train (phút) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | YOLO26s (CNN) | 0 | 100% | 0,5665 | 0,3312 | 0,701 | **0,734** | 0,717 | 0,721 | **16,2** | 140,8 |
| 1 | YOLO26s | 5 | 97% | 0,5638 | 0,3264 | 0,713 | 0,727 | 0,720 | 0,747 | 15,3 | 128,3 |
| 1 | YOLO26s | 11 | 45% | 0,5551 | 0,3204 | 0,729 | 0,698 | 0,713 | 0,727 | 15,2 | 124,9 |
| 1 | YOLO26s | 23 | 9% | 0,4145 | 0,2193 | 0,640 | 0,581 | 0,609 | 0,664 | 19,0¹ | 115,9 |
| 2 | **RF-DETR-S** (Transformer) | 0 | 100% | **0,6315** | **0,3671** | **0,749** | **0,734** | **0,741** | **0,758** | 52,6 | ≥42,8² |
| 2 | RT-DETR-L (Transformer) | 0 | 100% | 0,5734 | 0,3288 | 0,724 | 0,701 | 0,713 | 0,729 | 44,7 | 394,8 |

Precision, Recall, F1: IoU 0,5, ngưỡng confidence chọn theo F1 trên val. Accuracy (ảnh): đoán đúng ảnh có vi phạm hay không. Chi tiết ở §3.2b.

¹ Freeze không đổi kiến trúc, nên latency của 4 dòng YOLO26s lẽ ra phải bằng nhau. Chênh 15–19 ms là do đo trên các VM Colab khác nhau.

² Chỉ tính phiên Colab cuối, vì RF-DETR không ghi thời gian theo epoch nên đây là **cận dưới**. Ước tính theo tốc độ đo được: khoảng 22 phút/epoch × 18 epoch ≈ **400 phút**.

### 3.2 So với baseline

| Cấu hình | Δ mAP50 | Δ mAP50-95 | Thời gian train | Latency | Nhận xét |
|---|---|---|---|---|---|
| Freeze 5 | −0,003 | −0,005 | −9% | như nhau | Gần như không đổi |
| Freeze 11 | −0,011 | −0,011 | −11% | như nhau | Mất khoảng 1 điểm, tiết kiệm không đáng kể |
| Freeze 23 | **−0,152** | **−0,112** | −18% | như nhau | **Không nên dùng**: chỉ train head là quá ít |
| RF-DETR-S | **+0,065** | **+0,036** | ~×2,8 (ước tính) | ×3,3 | **Chính xác nhất**, đổi lại chậm hơn |
| RT-DETR-L | +0,007 | −0,002 | ×2,8 | ×2,8 | Ngang baseline nhưng chậm: không đáng |

### 3.2b Precision / Recall / F1 / Accuracy (ở ngưỡng confidence vận hành)

> Nguồn: `colab/results/compare/pr_metrics.md` và `pr_metrics.json`.
> Lệnh: `python colab/pr_metrics.py --data <PPE_Unified v1.1> --out colab/results/compare`. Không cần GPU: dùng file
> dự đoán đã lưu.
> Kiểm tra trước khi tính: `colab/pr_check.py` chấm lại cả 6 model bằng pycocotools, ra **đúng** AP50 trong `state.json`.
>
> **Cách tính:**
> - Một box dự đoán là **TP** khi IoU ≥ 0,5 với một box thật cùng lớp chưa được ghép.
> - **Ngưỡng confidence** chọn sao cho F1 trên **val** cao nhất, rồi áp nguyên ngưỡng đó lên test (không tinh chỉnh trên test).
> - Precision, Recall, F1 dạng *micro* tính gộp mọi box; *macro* là trung bình 12 lớp.
>
> **Về "Accuracy":** bài toán detection không có true negative ở mức box, nên không tính được (TP+TN)/tổng. Báo cáo hai chỉ số thay thế:
> - **Det. accuracy** = TP / (TP + FP + FN);
> - **Accuracy mức ảnh**: ảnh có vi phạm (có ít nhất một box `no_*`) hay không. Ở mức này có TN, nên accuracy tính đúng nghĩa.

| Hướng | Model | Freeze | Ngưỡng | **Precision** | **Recall** | **F1** | Det. accuracy | macro-P | macro-R | macro-F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | YOLO26s | 0 | 0,35 | 0,701 | **0,734** | 0,717 | 0,559 | 0,580 | **0,607** | 0,569 |
| 1 | YOLO26s | 5 | 0,34 | 0,713 | 0,727 | 0,720 | 0,562 | 0,591 | 0,593 | 0,571 |
| 1 | YOLO26s | 11 | 0,43 | 0,729 | 0,698 | 0,713 | 0,554 | 0,611 | 0,553 | 0,555 |
| 1 | YOLO26s | 23 | 0,34 | 0,640 | 0,581 | 0,609 | 0,438 | 0,495 | 0,374 | 0,396 |
| 2 | **RF-DETR-S** | 0 | 0,48 | **0,749** | 0,734 | **0,741** | **0,589** | **0,640** | 0,590 | **0,589** |
| 2 | RT-DETR-L | 0 | 0,60 | 0,724 | 0,701 | 0,713 | 0,554 | 0,599 | 0,557 | 0,550 |

**Mức ảnh: phát hiện ảnh có vi phạm** (1.795 ảnh test, 770 ảnh có vi phạm), ở cùng ngưỡng trên:

| Model | Freeze | **Accuracy** | Precision (vi phạm) | Recall (vi phạm) | Bỏ sót (FN) | Báo nhầm (FP) |
|---|---|---|---|---|---|---|
| YOLO26s | 0 | 0,721 | 0,631 | 0,844 | 120 | 380 |
| YOLO26s | 5 | 0,747 | 0,661 | 0,840 | 123 | 332 |
| YOLO26s | 11 | 0,727 | 0,653 | 0,775 | 173 | 318 |
| YOLO26s | 23 | 0,664 | 0,630 | 0,525 | 366 | 237 |
| **RF-DETR-S** | 0 | **0,758** | **0,669** | **0,861** | **107** | 328 |
| RT-DETR-L | 0 | 0,729 | 0,656 | 0,773 | 175 | 312 |

**Nhận xét:**
- Thứ hạng **giống bảng mAP**: RF-DETR-S cao nhất ở F1, Precision, Det. accuracy và accuracy mức ảnh. Freeze 23 thấp nhất.
- **RF-DETR-S so với baseline:** Precision cao hơn rõ (+0,048) trong khi Recall bằng nhau (0,734). Tức là phát hiện được bằng số box nhưng báo nhầm ít hơn: 1.283 FP so với 1.633.
- **Freeze 5** có F1 và accuracy mức ảnh hơi cao hơn baseline (+0,003 và +0,025), trong khi mAP thấp hơn 0,003. Khác biệt nhỏ như vậy với 1 seed **không đủ để kết luận**.
- **RT-DETR-L ở ngưỡng cố định 0,25:** Precision chỉ còn 0,46 (xem `pr_metrics.md`). Confidence của model này phân bố khác YOLO, nên ngưỡng phải chọn theo val (0,60), không dùng chung 0,25.
- **Lớp yếu ở mọi model:**
  - `goggles`: Recall ≤ 0,06 ở ngưỡng vận hành.
  - `no_goggles`: Precision ≈ 0,2.
  - `no_gloves`: Recall ≤ 0,34.
  - `no_boots`: chỉ có 4 box trong test.
  - Đây là giới hạn của dữ liệu và nhãn, nằm ngoài phạm vi so sánh model.
  - Riêng `goggles` của RF-DETR-S có AP50 0,38 nhưng Recall ở ngưỡng 0,48 chỉ 0,02: model tìm ra goggles nhưng với confidence thấp. Nếu cần bắt goggles thì phải dùng **ngưỡng riêng theo lớp**.

### 3.3 AP50 từng lớp trên test (pycocotools)

| Lớp | f0 | f5 | f11 | f23 | RF-DETR-S | RT-DETR-L |
|---|---|---|---|---|---|---|
| helmet | 0,904 | 0,906 | 0,900 | 0,804 | **0,913** | 0,900 |
| no_helmet | 0,896 | 0,887 | 0,899 | 0,848 | **0,914** | 0,882 |
| vest | 0,852 | 0,863 | 0,861 | 0,645 | **0,877** | 0,820 |
| no_vest | 0,352 | 0,455 | 0,355 | 0,152 | **0,536** | 0,324 |
| gloves | 0,664 | 0,661 | 0,648 | 0,549 | **0,720** | 0,660 |
| no_gloves | 0,365 | 0,313 | 0,324 | 0,179 | **0,452** | 0,361 |
| goggles | 0,029 | 0,021 | 0,040 | 0,048 | **0,384** | 0,202 |
| no_goggles | 0,277 | 0,265 | 0,255 | 0,050 | 0,288 | **0,294** |
| boots | 0,791 | 0,782 | 0,797 | 0,777 | **0,826** | 0,824 |
| no_boots | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 | 0,001 |
| mask | 0,889 | **0,913** | 0,847 | 0,577 | 0,899 | **0,913** |
| no_mask | **0,780** | 0,699 | 0,736 | 0,344 | 0,769 | 0,700 |

- RF-DETR-S cao nhất ở 9/12 lớp. Lợi thế lớn nhất ở các lớp nhỏ hoặc khó: goggles (+0,36 so với baseline), no_vest (+0,18), no_gloves (+0,09).
- `no_boots` ≈ 0 ở **mọi model**: đây là vấn đề dữ liệu (rất ít mẫu), không phải vấn đề model.

### 3.4 Kế hoạch ban đầu và kết quả thực tế

| Hạng mục | Kế hoạch (`colab/EXPERIMENT_PLAN.md`) | Thực tế | Đánh giá |
|---|---|---|---|
| Số run | 6 (4 freeze + 2 Transformer), seed 0 | 6/6 xong | ✅ |
| Evaluator của bảng gộp | pycocotools cho mọi dòng | pycocotools cho mọi dòng | ✅ |
| Tập test | v1.1: 1.795 ảnh, 5.216 box | 1.795 ảnh, 5.216 box (ghi trong `state.json`) | ✅ |
| Thời gian train YOLO f0 / f5 / f11 / f23 | ~1,8 / 1,8 / 1,4 / 1,5 h | 2,3 / 2,1 / 2,1 / 1,9 h | ⚠️ Lâu hơn 15–50% (f11 ước 2,8 phút/epoch, thực tế ~4,2) |
| Thời gian train RT-DETR-L | ~7,3 h (30 epoch) | 6,6 h (24 epoch, dừng sớm) | ✅ Ít hơn nhờ dừng sớm |
| Thời gian train RF-DETR-S | ~11 h (30 epoch) | ~6,7 h ước tính (18 epoch, dừng sớm) | ✅ Ít hơn nhờ dừng sớm |
| **Tổng GPU-giờ** (gồm setup và chấm điểm) | **~26 h** | **~23 h** | ✅ |
| Thời gian đồng hồ | ~10 h, sau sửa lại thành 1,5–2 ngày | ~25,5 h (khoảng 15 h chờ Colab hồi quota) | ✅ Trong khoảng đã sửa |
| Tái lập YOLO26s (Ultralytics, ±0,01) | 0,5791 | 0,5913 (Δ **+0,012**) | ⚠️ Vượt ngưỡng một chút, theo chiều **cao hơn** |
| Tái lập RT-DETR-L (Ultralytics, ±0,01) | 0,5796 | 0,5734 (Δ −0,006) | ✅ Tái lập được |
| Tái lập RF-DETR-S (pycocotools, ±0,01) | 0,6151 | 0,6315 (Δ **+0,016**) | ⚠️ Vượt ngưỡng, theo chiều **cao hơn** |

**Về hai mục ⚠️ tái lập:**
- Cả hai đều lệch theo chiều **cao hơn** số cũ.
- Nguyên nhân khả dĩ là khác môi trường:
  - torch 2.14.1 trên Colab, khác bản trên Kaggle cũ;
  - khác GPU;
  - RF-DETR được chấm bằng hai matcher khác nhau (notebook của Thịnh và `rfdetr_vs_yolo_eval.py`).
- Chỉ có 1 seed nên **không tách được** phần lệch do seed và phần do môi trường.

### 3.5 Kết luận

1. **Hướng 1 (freeze YOLO26s): không đáng.**
   - Thời gian train chỉ giảm 9–18%.
   - Độ chính xác giảm: nhẹ ở freeze 5 và 11, mạnh ở freeze 23 (−15 điểm mAP50).
   - Freeze không làm suy luận nhanh hơn.
   - → Giữ **full fine-tune (freeze 0)**.
2. **Hướng 2 (Transformer):**
   - **RF-DETR-S chính xác nhất:** mAP50 0,632, hơn YOLO26s 6,5 điểm, mạnh nhất ở các lớp nhỏ (goggles, no_vest). Đổi lại, chậm hơn ×3,3 (52,6 ms so với 16,2 ms) và nhiều tham số hơn ×3,2.
   - **RT-DETR-L:** không hơn YOLO26s mà chậm hơn nhiều, nên loại.
3. **Khuyến nghị:**
   - Cần real-time trên thiết bị yếu: **YOLO26s freeze 0**.
   - Ưu tiên độ chính xác và có GPU: **RF-DETR-S**.
4. **Đã kiểm chứng thêm (mục D, E):**
   - **Khoảng tin cậy bootstrap:** RF-DETR hơn YOLO26s và RT-DETR-L có ý nghĩa thống kê. f0 / f5 / f11 / RT-DETR-L so với nhau thì không phân biệt được.
   - **Xử lý mất cân bằng:** RFS và class-weighted loss không cải thiện đo được.
   - **Ensemble:** không đáng. Lỗi của các model trùng nhau, chi phí suy luận tăng gần 1,3 lần mà chỉ được +0,24 điểm.
   - **Chỉ train 2 lớp nón (mục F):** AP50 ngang bản 12 lớp ở cả YOLO26s và RF-DETR-S; mức ảnh thì YOLO26s 2 lớp kém hơn một chút. Lý do chọn 2 lớp chỉ là gọn.
   - **Hướng tiếp theo:** ngưỡng theo class, chuẩn hoá nhãn goggles / no_gloves, độ phân giải cao hơn hoặc chia ảnh thành ô (tiling), dữ liệu camera nhà máy.
5. **Hạn chế:**
   - Chỉ 1 seed mỗi cấu hình. Độ bất định do tập test đã đo bằng bootstrap; độ bất định do quá trình train (seed) thì chưa đo.
   - Test v1.1 còn khoảng 80 ảnh cùng camera CCTV với train (trùng cảnh, không trùng ảnh).
   - no_boots chỉ có 4 box test nên không đánh giá được.
   - Chưa đánh giá ngoài miền (không có dữ liệu SH17).
   - Latency đo trên VM Colab dùng chung nên dao động khoảng ±2 ms.
   - Nếu cần chặt chẽ hơn: chạy thêm seed 1 và 2, khoảng 23 GPU-giờ cho mỗi seed (cả 6 cấu hình).

### 3.6 File kết quả

| File | Nội dung |
|---|---|
| `colab/results/compare/compare.md`, `compare.json` | Bảng gộp, bảng tái lập, mọi run, AP từng lớp |
| `colab/results/compare/pr_metrics.md`, `pr_metrics.json` | Precision / Recall / F1 / accuracy (micro, macro, từng lớp, mức ảnh) |
| `colab/results/<tag>/state.json` | Toàn bộ chỉ số của run: siêu tham số, phiên bản, số ảnh, kết quả cả 2 evaluator |
| `colab/results/<tag>/*_best.pt`, `*_best.pth` | Trọng số tốt nhất (chọn theo val) |
| `colab/results/<tag>/*_test_preds.json`, `*_val_preds.json` | Dự đoán định dạng COCO, chấm lại được mà không cần GPU |
| `colab/results/<tag>/*_results.csv`, `*_metrics.csv` | Lịch sử từng epoch |
| `colab/results/leak_check/leak_summary.json`, `leak_pairs.csv`, `leak_pairs.html` | Kiểm tra trùng ảnh test ↔ train/val (mục C); script `colab/make_leak_check_notebook.py`, `colab/leak_check_run.sh` |
| `colab/results/data_audit/v1.1/` (từ `labels_v11.tar.gz`) | Nhãn, manifest, kích thước ảnh của v1.1, lấy về bằng `colab/make_data_audit_notebook.py` |
| `colab/results/data_audit/label_audit.html` | Gallery rà nhãn goggles / no_goggles / gloves / no_gloves / no_boots (mục D.4) |
| `colab/results/data_audit/audit.json` | Đếm nhãn, class hiếm, mAP + bootstrap CI, AP theo nguồn, kích thước box (`colab/data_audit.py`, mục D) |
| `colab/results/data_audit/fn_overlap.json`, `wbf_conf_types.json`, `perclass_threshold.json` | Chồng lấn FN, Ensemble WBF, ngưỡng theo class (`colab/fn_overlap.py`, `colab/wbf_conf_types.py`, `colab/perclass_threshold.py`, mục E) |
| `colab/results/d1_yolo26s_norfs/`, `colab/results/d2_yolo26s_clspw/` | 2 run ablation (mục D.1); notebook sinh bằng `colab/make_colab_notebook.py --no-rfs` / `--cls-pw 0.5`, chạy bằng `colab/fleet.sh` với `JOBS_FILE=fleet_jobs_d.txt` |
| `colab/results/h3_yolo26s_2cls/`, `colab/results/h3_rfdetr-s_2cls/` | 2 run hướng 2 lớp (mục F) |
| `colab/results/compare/helmet_2cls_ci.json` | Khoảng tin cậy lớp nón (`colab/helmet_2cls_ci.py`, mục F.3) |

## 4. Nhật ký

| Thời gian | Sự kiện |
|---|---|
| 19/12 18:40 | Khởi động 5 run song song trên 5 tài khoản Colab free (T4) |
| 19/12 19:48 | Chuyển sang cơ chế quota-safe: sao lưu checkpoint (last + best + lịch sử) **sau mỗi epoch**; tự chuyển tài khoản khi hết quota |
| 19/12 20:43–21:35 | ✅ Xong f23, f5, f0. Đã kiểm tra: f0 có epoch tốt nhất là 23, nên không bị ảnh hưởng bởi sự cố mất `best.pt` lúc đầu |
| 19/12 21:35–00:12 | ⚠️ Lỗi scheduler (đọc nhầm dòng `[colab] No active sessions` thành một session), đứng yên khoảng 2,5 giờ. **Đã sửa** |
| 19/12 22:41 | Tài khoản 2 và 3 bị cắt GPU giữa chừng (RT-DETR-L ở epoch 14, RF-DETR-S ở epoch 11) |
| 20/12 00:05 | ⚠️ `colab upload` từ chối file ≥ 200 MB. **Đã sửa:** cắt checkpoint thành phần 90 MB + sha256, ghép lại trên VM |
| 20/12 00:26 | ✅ Resume chéo tài khoản thành công: RT-DETR-L tiếp từ epoch 14, RF-DETR-S từ epoch 11 |
| 20/12 00:22–03:03 | Train tiếp: f11 tới 27/30, RT-DETR-L tới 22/30, RF-DETR-S tới 16/30 |
| 20/12 02:16–03:03 | Cả 3 VM bị thu hồi (hết quota) |
| 20/12 03:07–11:20 | ❌ **Cả 5 tài khoản Colab hết GPU free**: mọi lần xin T4 đều trả HTTP 503. Tài khoản không bị khoá (CPU runtime vẫn OK) |
| 20/12 09:14 | Sửa scheduler: dò lại GPU mỗi 1 h (thay vì 4 h), không giao 2 job vào cùng tài khoản, chỉ chạy một supervisor |
| 20/12 11:20 | **Chuyển 3 run còn lại sang Kaggle** (tài khoản `trungdngl`: 30 h GPU/tuần, chưa dùng giờ nào). Scheduler Colab tạm dừng để tránh chạy trùng |
| 20/12 11:28 | ✅ Upload dataset checkpoint `trungdngl/aap-colab-resume` (1,3 GB, khoảng 5 phút) |
| 20/12 11:30 | 3 kernel Kaggle được đẩy lên và chạy trên GPU T4 |
| 20/12 ~11:35 | ❌ **Cả 3 kernel lỗi ngay ở cell cài thư viện:** tài khoản Kaggle `trungdngl` **không có Internet** trong notebook (chưa xác minh số điện thoại). Đã chứng minh bằng một kernel dò chỉ chạy CPU: `pypi.org` → "Temporary failure in name resolution". Chưa tốn giờ GPU nào (quota vẫn 30 h) |
| 20/12 11:55 | Đang làm bộ **wheel offline** (ultralytics 8.4.249, rfdetr 1.13.2, pycocotools) cho Python 3.13 của Kaggle, đóng thành dataset riêng để kernel `pip install --no-index` không cần mạng |
| 20/12 16:38 | ✅ Bộ wheel offline xong (92 wheel, 342 MB). Đã test cài offline trong container Python 3.13 **không mạng**: resolve đủ. Upload thành dataset riêng `trungdngl/aap-offline-wheels` |
| 20/12 16:50 | ✅ Notebook f11 trên Kaggle cài offline thành công, khôi phục đúng checkpoint epoch 27… |
| 20/12 16:52 | ❌ …nhưng **không có GPU**: `torch.cuda.is_available() == False` dù đã yêu cầu `--accelerator NvidiaTeslaT4`. Tài khoản Kaggle chưa xác minh số điện thoại thì **không được dùng cả GPU lẫn Internet**. Quota vẫn 0/30 h vì Kaggle không cấp GPU. **Không tự xử lý được** |
| 20/12 16:55 | Bật lại scheduler Colab (dò GPU mỗi giờ trên 5 tài khoản), làm phương án song song |

| 20/12 17:00 | **Bỏ hẳn Kaggle** theo yêu cầu, chỉ chạy tiếp trên Colab. Thử GPU ngay trên cả 5 tài khoản (09:53–09:59 UTC): đều **chưa có GPU**. Scheduler tự thử lại mỗi giờ (lần sau ~10:54 UTC) và tự resume từ checkpoint khi có GPU |

| 20/12 ~18:00–20:04 | ✅ **Colab cấp GPU lại**, scheduler tự resume cả 3 run và chạy xong: f11 (epoch 28→30), RT-DETR-L (epoch 23→24, **early stop**, patience 10, val mAP50 tốt nhất 0.656 ở epoch 14), RF-DETR-S (epoch 17, **early stop**: val mAP50-95 tốt nhất 0.443 ở epoch 7, cộng 10 epoch patience). Supervisor `FINALIZED` lúc 20:04 và đã tự sinh `colab/results/compare/` |
| 20/12 20:40 | Sửa `colab/compare_with_t4.py`: cột Train (min) trước đây chỉ tính **phiên Colab cuối**. Giờ cộng các đoạn của cột `time` trong results.csv (f11: 13.4 → 124.9 phút, RT-DETR-L: 35.4 → 394.8 phút). RF-DETR không ghi thời gian theo epoch nên giữ ≥42.8* (cận dưới) |
| 20/12 ~22:00 | Kiểm tra rò rỉ test ↔ train mức metadata: **0 trùng**. Kiểm tra trên pixel chạy trên Colab lúc 23:20: **v1.1 có 0 ảnh trùng y hệt, 1 cặp gần như trùng ảnh**; v1 đối chứng có 233 ảnh. Xem mục 2.1 |
| 20/12 23:36 | Khởi chạy 2 run ablation bằng `colab/fleet.sh` (tài khoản 2–5). Bỏ run copy-paste vì Ultralytics chỉ copy-paste khi nhãn có segment |
| 20/12 23:47 | ✅ Job `data_audit` lấy nhãn v1.1 về máy. Lần 1 trên tài khoản 1 (CPU) bị mất VM sau 5 phút; chạy lại trên tài khoản 5. Phân tích việc 3–9 → mục D |
| 21/12 02:46 | ✅ Xong 2 run ablation d1 (không RFS) và d2 (RFS + cls_pw 0,5) trên Colab; kết quả ở mục D.1 |
| 21/12 ~03:30 | ✅ Phân tích False Negative / Ensemble (mục E): Jaccard FN 0,74, WBF tốt nhất +0,24 điểm → không làm Ensemble |
| 24/12 23:28 | Thêm tuỳ chọn `--classes`, kế hoạch và smoke test cho hướng 2 lớp (đề xuất của Hải và anh Đạt) |
| 25/12 ~02:00 | ✅ Xong `h3_yolo26s_2cls`: ngang bản 12 lớp (Δ −0,0024) |
| 25/12 04:07 | ⚠️ `h3_rfdetr-s_2cls` mất VM sau epoch 5, tài khoản 1 hết GPU (HTTP 503) |
| 25/12 23:02 | ✅ Xong `h3_rfdetr-s_2cls`: resume từ epoch 5 trên tài khoản 2, dừng sớm; ngang bản 12 lớp (Δ −0,0036) |
| 26/12 | Tính Accuracy / Precision / Recall / F1 / AUC-ROC / Log loss cho 2 ablation và 2 run 2 lớp, đưa vào bảng chính. Phát hiện YOLO26s 2 lớp bỏ sót nhiều ảnh vi phạm hơn bản 12 lớp (27 so với 19) |

## 5. Phương án Kaggle (ĐÃ BỎ, giữ để tham khảo)

Mục tiêu là chạy nốt 3 run dở trên Kaggle trong lúc Colab hết GPU. Đã bỏ vì tài khoản `trungdngl` chưa xác minh số
điện thoại, nên kernel không có Internet và không có GPU. Không tốn giờ GPU Kaggle nào.

Những thứ còn lại trên Kaggle (không dùng nữa):
- dataset `trungdngl/aap-colab-resume` (checkpoint);
- dataset `trungdngl/aap-offline-wheels` (92 wheel cho Python 3.13);
- 3 kernel `trungdngl/aap-resume-*`;
- trong repo: `colab/make_kaggle_resume.py`, `kaggle_*.sh`, `colab/make_wheels.sh`, `colab/wheels_selftest.sh`.

## 6. Lệnh

```powershell
python colab/compare_with_t4.py --out colab/results/compare   # sinh lại bảng gộp, không cần GPU hay Docker
docker exec aap-colab bash fleet_status.sh                     # trạng thái job và tài khoản Colab (cần Docker)
```

Để chạy thêm seed:
1. Sinh notebook với `--seeds 1 2` (xem `colab/README.md`).
2. Thêm tag vào `colab/fleet_jobs.txt`.
3. Bật scheduler: `docker exec -d aap-colab bash fleet_supervisor.sh`.
