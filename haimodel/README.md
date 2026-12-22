# haimodel: thí nghiệm nón bảo hộ (helmet / no_helmet) trên PPE-Unified v1.1

Thư mục này chứa thí nghiệm riêng của Hải, chạy trên Kaggle (Tesla T4). Code chính của repo
(`ppe/`, `src/`, ...) không bị sửa.

Lý do: nhà máy chỉ cần phát hiện nón bảo hộ (hành vi #1 và #5 trong slide 4), nên các thí nghiệm tập trung vào
2 lớp `helmet` / `no_helmet`.

**Báo cáo so sánh chi tiết: [`experiments/results/BAO_CAO_SO_SANH.md`](experiments/results/BAO_CAO_SO_SANH.md)**, bằng chứng (notebook có output): [`experiments/results/evidence/`](experiments/results/evidence/).

**Trạng thái mới nhất, kết quả và việc còn lại: xem [`STATUS.md`](STATUS.md).** RF-DETR-S (B) và `verify_dat`
chưa có kết quả, sẽ được bổ sung sau.

## Các thí nghiệm

| Thư mục | Câu hỏi | Trạng thái |
|---|---|---|
| `experiments/helmet_2cls/` | YOLO26s train 2 lớp có bắt nón tốt hơn 12 lớp không? Train bằng MuSGD có hơn AdamW không? | 2 vs 12 lớp: xong. MuSGD: xong |
| `experiments/transformer_vs_yolo/` | A: YOLO26 freeze / RT-DETR-L ở 2.000 và 5.822 ảnh; B: RF-DETR-S ở 2.000 và 5.822 ảnh; C: YOLO26l train trên toàn bộ dữ liệu | A, C: xong. B: chưa có kết quả |
| `experiments/verify_dat/` | Bảng T4 YOLO26s (v1fix vs v1.1) có tái lập được bằng code gốc không? (Colab) | Đang chạy |
| `experiments/results/` | Kết quả tải từ Kaggle (csv/json/log, **không** gồm trọng số `.pt`) | |
| `diagrams/` | Sơ đồ so sánh Faster R-CNN / YOLO / DETR | |
| `tests/` | Test chạy trên máy (dữ liệu giả, không cần GPU) cho các notebook | |

## Tái lập

- Mọi seed nằm ở một chỗ: `experiments/repro_seed.py` (`SEEDS`). Checklist: `experiments/REPRODUCIBILITY.md`.
- Thư viện được ghim: `ultralytics==8.4.249`, `rfdetr[train]==1.13.2`. Dataset: Kaggle `quocdatlam/ppe-unified-v1fix-v11` (thư mục `v1.1/`).
- Notebook được sinh từ `make_notebook.py` / `make_notebooks.py`. Sửa generator, đừng sửa `.ipynb` bằng tay.
- So kết quả giữa 2 lần chạy: `python experiments/repro_compare.py a/repro.json b/repro.json [a/runs.csv b/runs.csv]`.
- Test: `python tests/test_nb.py experiments/helmet_2cls/helmet_2cls_colab.ipynb`,
  `python tests/test_tvy.py experiments/transformer_vs_yolo`, `python tests/test_b_mock.py experiments/transformer_vs_yolo`,
  `python experiments/verify_dat/test_resume.py` (cần torch CPU + ultralytics).

## Lưu ý khi đọc số

- Mỗi cấu hình mới chạy **1 seed**. Chênh dưới 0,01 AP50 coi như ngang nhau (nhiễu seed khoảng 0,003–0,01).
- Notebook 2 vs 12 lớp chấm bằng bộ chấm của Ultralytics. Notebook A/B/C chấm bằng pycocotools. Hai bộ chấm cho số lệch nhau một chút.
- Các lần chạy YOLO26 với `optimizer=auto` và 30 epoch thực tế dùng **AdamW**, không phải MuSGD (xem STATUS.md).
