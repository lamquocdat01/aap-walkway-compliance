# Thí nghiệm: Transformer vs YOLO (cùng cỡ model, và theo lượng dữ liệu)

**Trạng thái (21/12/2026):** code đã viết; phần dữ liệu và bộ chấm đã test trên dữ liệu giả. Phần train và dự đoán
(Ultralytics, rfdetr) **chưa chạy thử**, cần GPU. Chưa có kết quả.

## Câu hỏi
1. **Cùng cỡ model:** RF-DETR-S (32,05 triệu tham số) hơn YOLO26s (10,0 triệu) 0,065 mAP50 (bảng anh Dũng). Do kiến trúc hay do to hơn?
   RF-DETR N/S/M dùng chung encoder DINOv2-S (khoảng 30 triệu), nên không có RF-DETR cỡ 10 triệu; so với **YOLO26l (26,3 triệu)**.
2. **Ít dữ liệu (2.000 ảnh) và dữ liệu vừa (6.000 ảnh), chỉ helmet/no_helmet:** Transformer có hơn YOLO không, freeze có giúp YOLO khi ít dữ liệu không?

## Thiết kế
| Notebook (Kaggle) | Dữ liệu | Model |
|---|---|---|
| `tvy-a-ultra-lowdata` | 2 lớp; train 2.000 và 6.000 ảnh | YOLO26s f0, f5, f11; RT-DETR-L; YOLO26l f0. Chấm lại best.pt `2cls`/`12cls` của kernel `helmet-2cls-vs-12cls` làm điểm "toàn bộ dữ liệu" |
| `tvy-b-rfdetr-lowdata` | như A | RF-DETR-S |
| `tvy-c-yolo26l-full` | 12 lớp, toàn bộ train v1.1 + RFS | YOLO26l f0 |

- Tập con: hoán vị cố định (seed 0) các ảnh train có nhãn nón; 2.000 nằm trọn trong 6.000. Val: 1.000 ảnh val có nhãn
  nón, cố định. Test: **toàn bộ** 1.795 ảnh test v1.1. Không RFS ở tập con 2 lớp.
- Siêu tham số: YOLO như cũ (30 epoch, 640, batch 16, optimizer auto, patience 10); RT-DETR-L batch 8, AdamW 1e-4;
  RF-DETR-S batch 8 × accum 2, lr 1e-4, 640, EMA, early stop 10 (như bản anh Dũng). Seed 0.
- **Một bộ chấm chung:** pycocotools, maxDets 300, conf 0,001; mAP tính thẳng từ mảng precision. Latency: một lần gọi
  `predict` batch 1 trên GPU T4, PyTorch eager, gồm tiền/hậu xử lý (không phải ONNX/TensorRT).
- Thử nghiệm 1 so YOLO26l với số RF-DETR-S (0,6315) và RT-DETR-L (0,5734) của anh Dũng: cùng test, cùng kiểu chấm,
  nhưng khác môi trường (lệch có thể khoảng 0,01).

## Ước tính GPU T4: A khoảng 8–10 h, B khoảng 4–5 h, C khoảng 4–6 h (chưa đo)

## Chạy
`python make_notebooks.py` sinh `kaggle/<slug>/`; đẩy bằng `python -m kaggle kernels push -p kaggle/<slug> --accelerator NvidiaTeslaT4`.
Resume: Add Input output lần chạy trước của chính notebook đó. Đặt `QUICK_TEST = True` để chạy thử trước.
