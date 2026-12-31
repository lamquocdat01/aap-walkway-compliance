# Checkpoint — thí nghiệm PPE (helmet), 22/12/2026

## Bối cảnh ngắn
- Repo anh Đạt: `aap-walkway-compliance/` (PPE-Unified v1.1, 12 lớp, YOLO26s). Run của anh Dũng: `PROGRESS.md` (chạy riêng).
- Nhà máy chỉ cần helmet / no_helmet (hành vi #1 và #5) → các thí nghiệm của mình tập trung vào 2 lớp này.
- Code của mình: `experiments/` (generator notebook, seed, checklist tái lập). Kaggle account: `haihoang1999`, GPU T4.

## Trạng thái các thí nghiệm

| Kernel Kaggle | Nội dung | Trạng thái |
|---|---|---|
| `helmet-2cls-vs-12cls` | YOLO26s train 2 lớp vs 12 lớp, full v1.1, seed 0 | **XONG** — kết quả ở `experiments/results/helmet_2cls/` |
| `tvy-c-yolo26l-full` | YOLO26l 12 lớp full data + RFS | **XONG** — `experiments/results/tvy_c_yolo26l_full/`: helmet 0,9021, no_helmet 0,9025, mAP50 12 lớp 0,5764, 26,19M tham số, 50 ms, train 338 phút |
| `tvy-b-rfdetr-lowdata` | RF-DETR-S, 2.000 và 5.822 ảnh helmet/no_helmet | **XONG** (bản 4, chạy trên tài khoản Kaggle của một thành viên khác). Mới có notebook output: `experiments/results/evidence/tvy-b-rfdetr-lowdata_v4_output.ipynb`, chưa có `state.json`. Bản 3 lỗi `rfdetr.__version__` lúc ghi kết quả. Test giả lập: `tests/test_b_mock.py` |
| `tvy-a-ultra-lowdata` | YOLO26s f0/f5/f11, RT-DETR-L, YOLO26l f0 ở 2.000/5.822 ảnh | **XONG** — `experiments/results/tvy_a_ultra_lowdata/` |
| `helmet-2cls-musgd` | YOLO26s 2 lớp, ép `optimizer=MuSGD, lr0=0.01` (mọi run trước thực tế là AdamW vì `auto` + 30 epoch < 10.000 bước) | **XONG** — `experiments/results/helmet_2cls_musgd/` |
| (Colab) `experiments/verify_dat/` | Chạy lại bảng T4 YOLO26s (v1fix/v1.1 × seed 0, 1) bằng code gốc, ngưỡng kết luận đặt trước | Đang chạy, chưa có kết quả |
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

## Kết quả A và B: ít dữ liệu, 2 lớp (seed 0, test 1.795 ảnh, chấm bằng pycocotools)

| Model | mAP50 (2.000 ảnh) | mAP50 (5.822 ảnh) | mAP50-95 (2.000 / 5.822) | Latency T4 |
|---|---|---|---|---|
| YOLO26s f0 | 0,7978 | 0,8332 | 0,3893 / 0,4132 | 17 ms |
| YOLO26s f5 | 0,7957 | 0,8132 | 0,3859 / 0,3990 | 17 ms |
| YOLO26s f11 | 0,7905 | 0,8129 | 0,3831 / 0,3962 | 17 ms |
| YOLO26l f0 | 0,8233 | 0,8355 | 0,4098 / 0,4161 | 48 ms |
| RT-DETR-L | 0,7029 | 0,7924 | 0,3399 / 0,3917 | 67–68 ms |
| RF-DETR-S (B) | 0,8004 | 0,8119 | 0,3925 / 0,4084 | 50 ms |

- Đối chiếu: YOLO26s 2 lớp train đầy đủ (12.566 ảnh + 1.923 bản sao RFS), cùng bộ chấm: mAP50 0,9080, mAP50-95 0,4565.
- **Mốc "6.000" thực tế là 5.822 ảnh**: đó là toàn bộ ảnh train có nhãn helmet/no_helmet. Cột `n_train` trong `runs.csv` và
  tên run vẫn ghi 6000; số đúng nằm ở `results/repro.json`.
- Vì vậy phần tăng từ 0,833 lên 0,908 ở bản train đầy đủ không đến từ ảnh có nhãn nón mới. Có thể do ảnh không có nhãn nón,
  bản sao RFS hoặc nhiều bước train hơn; chưa tách được nguyên nhân.
- RT-DETR-L thấp hơn YOLO26 ở cả hai mốc. RF-DETR-S ngang YOLO26s ở 2.000 ảnh, kém 0,021 ở 5.822 ảnh; `helmet` cao nhất nhưng
  `no_helmet` thấp hơn YOLO26s (0,7266 so với 0,7897 ở 5.822 ảnh). Chi tiết: `experiments/results/BAO_CAO_SO_SANH.md` mục 8.1.
- Freeze không cải thiện mAP50, chỉ giảm thời gian train.

## Kết quả MuSGD vs AdamW (YOLO26s, 2 lớp, seed 0, chấm bằng Ultralytics)

| Optimizer | helmet AP50 | no_helmet AP50 | mAP50 | mAP50-95 | train (phút) |
|---|---|---|---|---|---|
| AdamW (`auto`) | 0,9011 | 0,9104 | 0,9058 | 0,4624 | 119,0 |
| MuSGD, lr0 0,01 | 0,8970 | 0,9064 | 0,9017 | 0,4545 | 139,9 |

Ngang nhau (chênh 0,004 AP50, 1 seed).

## Việc tiếp theo
1. Bổ sung `state.json` và `results/` của B để đối chiếu với notebook.
2. Đọc kết quả `verify_dat` theo ngưỡng đặt trước khi chạy xong.
3. (Tuỳ chọn) seed 1 cho 2 lớp vs 12 lớp, hoặc arm `2cls_clean`.

## Lệnh hữu ích
```
python -m kaggle kernels status haihoang1999/<slug>
python -m kaggle kernels output haihoang1999/<slug> -p <dir> --file-pattern ".*\.(csv|json|log)$"
python -m kaggle kernels push -p experiments/transformer_vs_yolo/kaggle/<slug> --accelerator NvidiaTeslaT4
```
