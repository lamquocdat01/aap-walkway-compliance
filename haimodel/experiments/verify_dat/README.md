# Kiểm tra lại bảng T4 YOLO26s của anh Đạt (Colab)

**Số cần kiểm tra** (lấy từ `ppe/benchmark/results/t4/yolo26s/state.json` trong repo anh Đạt), mAP50 trên tập test:

| Run | v1fix (split bị rò rỉ) | v1.1 (split sạch) |
|---|---|---|
| seed 0 | 0,7987 | 0,5791 |
| seed 1 | 0,8015 | 0,5818 |
| Chênh v1fix − v1.1 (trung bình) | 0,2197 | |

**Cách kiểm tra:** chạy lại bằng **chính code của anh ấy** (`ppe/benchmark/kaggle/make_t4_notebooks.py`), cùng seed 0 và 1,
`deterministic=True`. Chỉ khác 3 điểm:

1. Thêm cell bọc ngoài cho Colab: tải dataset vào `/content/kaggle/input/`, kiểm SHA256 **toàn bộ file** so với bản công bố,
   đặt seed toàn cục và `CUBLAS_WORKSPACE_CONFIG`, tự resume từ Google Drive, sao lưu lên Drive mỗi 5 phút.
2. Đổi mọi đường dẫn `/kaggle/...` thành `/content/kaggle/...`, vì Colab có `/kaggle/input` chỉ đọc. Chỉ thay chuỗi đường dẫn.
3. Ghim `ultralytics==8.4.249`. Bản gốc không ghim phiên bản, và file log trong repo của anh ấy rỗng (0 byte), nên không
   biết anh ấy đã dùng bản nào.

Test trên máy xác nhận: các cell gốc giữ nguyên, chỉ khác dòng `pip install` và các chuỗi đường dẫn.

**Ngưỡng kết luận, đặt trước khi chạy** (|Δ mAP50_test| của từng run):

| Mức lệch | Kết luận |
|---|---|
| ≤ 0,010 | KHỚP |
| ≤ 0,030 | LỆCH NHẸ (thường do khác phiên bản thư viện) |
| > 0,030 | KHÔNG KHỚP |

Với khoảng chênh v1fix − v1.1: KHỚP nếu lệch không quá 0,02 so với 0,2197.

**Cách chạy:**
1. Mở `verify_dat_t4_colab.ipynb` trên Colab, chọn Runtime > T4 GPU.
2. Không cần tài khoản Kaggle: dataset công khai, notebook tải ẩn danh (version 3).
3. Run all.
4. Nếu bị ngắt, Run all lại: notebook bỏ qua run đã xong và chạy tiếp run dở từ `last.pt` trên Drive
   (phải thấy dòng `KHÔI PHỤC ...` rồi `MID-RUN RESUME`). Số của run resume có thể lệch nhẹ so với chạy một mạch.

Thời gian: khoảng 2 giờ GPU mỗi run, 4 run khoảng 8 giờ. Kết quả nằm trong Drive `verify_dat_t4/results/`
(`verify_report.csv`, `verify_report.json`, `repro.json`).

**Đã biết trước khi chạy:** trong thí nghiệm helmet_2cls, nhánh 12 lớp chạy bằng code của mình (cùng siêu tham số và RFS)
cho mAP50_test 0,5885, so với 0,5791 của anh ấy ở v1.1 seed 0. Lệch +0,009, vẫn ở mức KHỚP. Docstring của anh ấy ghi
"optimizer auto (MuSGD)", nhưng với 30 epoch thì `auto` thực tế chọn AdamW.

Sinh lại notebook: `python make_colab.py`.
