# Checkpoint — thí nghiệm PPE (helmet), 21/12/2026 17:50

## Bối cảnh ngắn
- Repo anh Đạt: `aap-walkway-compliance/` (PPE-Unified v1.1, 12 lớp, YOLO26s). Run của anh Dũng: `PROGRESS.md` (chạy riêng).
- Nhà máy chỉ cần helmet / no_helmet (hành vi #1 và #5) → các thí nghiệm của mình tập trung vào 2 lớp này.
- Code của mình: `experiments/` (generator notebook, seed, checklist tái lập). Kaggle account: `haihoang1999`, GPU T4.

## Trạng thái các thí nghiệm

| Kernel Kaggle | Nội dung | Trạng thái |
|---|---|---|
| `helmet-2cls-vs-12cls` | YOLO26s train 2 lớp vs 12 lớp, full v1.1, seed 0 | **XONG** — kết quả ở `experiments/results/helmet_2cls/` |
| `tvy-c-yolo26l-full` | YOLO26l 12 lớp full data + RFS | **XONG** — `experiments/results/tvy_c_yolo26l_full/`: helmet 0,9021, no_helmet 0,9025, mAP50 12 lớp 0,5764, 26,19M tham số, 50 ms, train 338 phút |
| `tvy-b-rfdetr-lowdata` | RF-DETR-S, 2.000 và 6.000 ảnh helmet/no_helmet | Chờ đẩy **bản 4**. Lỗi bản 1: thiếu `faster_coco_eval` → `rfdetr[train]`. Bản 2: `class_id` ngoài `class_names` → `rf_pred` dùng `class_name`. Bản 3: chấm xong (class_names đúng, bỏ 18.288 box điểm thấp id=2) nhưng lỗi `rfdetr.__version__` → dùng `importlib.metadata`. Đã có test giả lập đầu-cuối `tests/test_b_mock.py` |
| `tvy-a-ultra-lowdata` | YOLO26s f0/f5/f11, RT-DETR-L, YOLO26l f0 ở 2.000/6.000 ảnh | Đang chạy |
| `helmet-2cls-musgd` | YOLO26s 2 lớp, ép `optimizer=MuSGD, lr0=0.01` (mọi run trước thực tế là AdamW vì `auto` + 30 epoch < 10.000 bước). So với 2cls AdamW (0,9011/0,9104) | Đã đẩy 23:35, QUEUED/chạy |
| `tvy-a-ultra-lowdata-quick` | Chạy thử A (2 epoch, 200 ảnh, code cũ chưa seed) | Xong, pipeline chạy thông; số AP không dùng được |

## Kết quả đã có: 2 lớp vs 12 lớp (YOLO26s, seed 0, test 1.795 ảnh)

| Arm | helmet AP50 | no_helmet AP50 | pair AP50 | pair AP50-95 | train (phút) |
|---|---|---|---|---|---|
| 12 lớp | 0,8957 | 0,9041 | 0,8999 | 0,4462 | 122,2 |
| 2 lớp | 0,9011 | 0,9104 | 0,9058 | 0,4624 | 119,0 |
| Δ (2 − 12) | +0,0054 | +0,0063 | +0,0059 | +0,0162 | |

- Kết luận theo luật đặt trước: **ngang nhau** ở AP50 (Δ < 0,02 cả 2 lớp). AP50-95 nhích +0,016 (box chính xác hơn chút) — 1 seed, chưa đủ kết luận.
- Đối chiếu anh Đạt 12 lớp: s0 (0,8981 / 0,9076), s1 (0,8985 / 0,9156) → số 12 lớp của mình khớp trong khoảng nhiễu seed.
- Môi trường Kaggle: ultralytics 8.4.249, **torch 2.11.0+cu130** (khác Colab 2.14.1), Tesla T4.
- `label_check.csv`: nguồn **c** có nhiều ảnh nghi thiếu nhãn nón (train 4.139 / val 889 / test 520) → ứng viên cho arm `2cls_clean`.

## Việc tiếp theo
1. Chờ C, B (bản 2), A xong → `kaggle kernels output` (chỉ csv/json/log, không .pt) vào `experiments/results/<tên>/`.
2. Kiểm tra B bản 2 qua được bước cài `rfdetr[train]`; kiểm tra AP của A có hợp lý (bản chạy thử cho AP ~0 vì chỉ 2 epoch).
3. Tổng hợp bảng Transformer vs YOLO (cùng cỡ model; low-data 2k/6k).
4. (Tuỳ chọn) chạy seed 1 cho 2 lớp vs 12 lớp, hoặc arm `2cls_clean`.
5. **Push git** — user đã chốt: thư mục `haimodel/` trong repo anh Đạt, **nhánh riêng `haimodel`** (không vào main), **chỉ sau khi tất cả kernel xong**. Không đưa `.pt` và ảnh. Trước push: `gh auth status` = `haihpse150218`, kiểm tra email tác giả.

## Lệnh hữu ích
```
python -m kaggle kernels status haihoang1999/<slug>
python -m kaggle kernels output haihoang1999/<slug> -p <dir> --file-pattern ".*\.(csv|json|log)$"
python -m kaggle kernels push -p experiments/transformer_vs_yolo/kaggle/<slug> --accelerator NvidiaTeslaT4
```
Nếu phiên Claude mới: lệnh nền đẩy A sẽ mất → đẩy A bằng tay (lệnh push ở trên) khi có slot trống.
