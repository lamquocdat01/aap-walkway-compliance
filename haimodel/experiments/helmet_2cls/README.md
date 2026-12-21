# Thí nghiệm: YOLO26s 2 lớp (helmet/no_helmet) vs 12 lớp

**Trạng thái (21/12/2026):**
- Chạy thử QUICK_TEST trên Colab: pipeline chạy hết, không lỗi. Số liệu chạy thử **không dùng được** (tập con 10% lấy theo
  tên file nên lệch về một nguồn; đã sửa thành lấy mẫu ngẫu nhiên có seed).
- Chạy thật: kernel Kaggle riêng tư `haihoang1999/helmet-2cls-vs-12cls`, version 1, GPU T4, đẩy lúc ~11:40. Chưa có kết quả.

## 1. Câu hỏi

Nhà máy chỉ yêu cầu phát hiện **không đội nón bảo hộ** (hành vi 1 và 5, slide 4 của anh Đạt), nhưng PPE_04 được
train với 12 lớp. Câu hỏi: **train model chỉ 2 lớp (helmet, no_helmet) có bắt nón tốt hơn model 12 lớp không?**

Chưa có ai đo câu này. Không giả định trước là 2 lớp sẽ tốt hơn: model 12 lớp đã đạt AP50 khoảng 0,90 ở cả hai lớp nón.

## 2. Thiết kế

| | Nhánh `12cls` (đối chứng) | Nhánh `2cls` | Nhánh `2cls_clean` (tuỳ chọn) |
|---|---|---|---|
| Nhãn | 12 lớp như gốc | chỉ helmet, no_helmet; các box khác bị bỏ (thành nền) | như `2cls` |
| Ảnh train | 12.566 + bản sao RFS | **giống hệt** `12cls` (RFS tính theo 12 lớp) | bỏ ảnh "nghi thiếu nhãn nón" khỏi train/val |
| Val, test | v1.1 | v1.1 (cùng ảnh) | test giữ nguyên |

- **Chỉ một biến thay đổi** giữa `12cls` và `2cls`: tập nhãn. Mọi thứ khác giống nhau: ảnh, split v1.1, siêu tham số
  (giống `kaggle/make_t4_notebooks.py` của anh Đạt: 30 epoch, 640, batch 16, optimizer auto, lr0 0,01, patience 10),
  seed, thư viện (ultralytics 8.4.249, như bản chạy của anh Dũng), GPU T4.
- **Vì sao chạy lại `12cls`:** baseline của anh Đạt không ghi phiên bản thư viện (log trống), và bản chạy lại của anh Dũng
  lệch +0,012 mAP50 so với anh Đạt. Để so sánh không lẫn sai số do môi trường, cả hai nhánh phải chạy trong cùng notebook.
- **"Nghi thiếu nhãn nón":** ảnh có box ở đầu người (mask, no_mask, goggles, no_goggles) nhưng không có box helmet
  hay no_helmet. Với model 2 lớp, cái nón trong ảnh đó bị học thành nền. Notebook đếm loại ảnh này theo từng nguồn
  A/B/C trước khi train; nếu nhiều thì chạy thêm `2cls_clean`.

## 3. Chỉ số và luật kết luận (đặt trước khi có kết quả)

Chấm bằng **Ultralytics `model.val` trên test v1.1** (1.795 ảnh), checkpoint tốt nhất theo val.

- **Chính:** AP50 của `helmet` và của `no_helmet`.
- **Phụ:** AP50-95 của 2 lớp (box có khít không); P, R từng lớp; thời gian suy luận.

Biên độ dao động theo seed (2 seed của anh Đạt, 12 lớp, v1.1): helmet 0,8981 / 0,8985, no_helmet 0,9076 / 0,9156,
tức khoảng 0,01. Vì vậy:

| Δ = `2cls` − `12cls` | Kết luận |
|---|---|
| cả hai lớp ≥ +0,02 | 2 lớp tốt hơn rõ |
| cả hai lớp ≤ −0,02 | 12 lớp tốt hơn rõ |
| trung bình 2 lớp trong ±0,01 | ngang nhau: giữ 12 lớp (không mất gì) |
| còn lại | mơ hồ: chạy thêm seed 1 cho cả hai nhánh |

Một seed không cho khoảng tin cậy; kết luận chỉ áp cho bộ PPE-Unified v1.1, **không** nói được gì về ảnh camera nhà máy.

## 4. Cách chạy (Colab, GPU T4 free)

1. Mở `helmet_2cls_colab.ipynb` trên Colab: File > Upload notebook.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run all. Notebook mount Google Drive và ghi `state.json`, `runs/`, `results/` vào `MyDrive/helmet_2cls`.
4. Bị ngắt (hết quota, mất kết nối) thì mở lại và Run all: run đã xong được bỏ qua, run dở tự resume từ `last.pt`.
5. Dataset `quocdatlam/ppe-unified-v1fix-v11` là public, tải bằng `kagglehub`. Nếu bị đòi đăng nhập, thêm
   `KAGGLE_USERNAME` và `KAGGLE_KEY` vào **Colab Secrets** (biểu tượng chìa khoá). Không ghi key vào notebook.

**Hoặc chạy trên Kaggle** (cần tài khoản đã xác minh số điện thoại để có GPU và Internet):
1. New Notebook > File > Import notebook > chọn `helmet_2cls_colab.ipynb`.
2. Add Input: dataset `quocdatlam/ppe-unified-v1fix-v11`.
3. Settings: Accelerator **GPU T4** (giống baseline), Internet **ON**.
4. Save Version > **Save & Run All** (chạy nền, tắt máy được). Hai nhánh khoảng 5 h, vừa một phiên 12 h.
5. Kết quả nằm trong Output. Nếu phiên bị dừng giữa chừng: Add Input output của lần chạy đó rồi Save & Run All lại.

**Nên chạy thử trước:** đặt `QUICK_TEST = True` (2 epoch, 10% dữ liệu, khoảng 10 phút) để kiểm tra pipeline, rồi xoá
thư mục `MyDrive/helmet_2cls` và chạy thật với `QUICK_TEST = False`.

**Chi phí ước tính:** khoảng 2–2,5 h GPU mỗi run (YOLO26s f0 của anh Dũng: 140,8 phút trên Colab T4).
2 nhánh × 1 seed ≈ 4,5–5 h, có thể phải chia 2 phiên Colab. Thêm seed 1: gấp đôi.

## 5. File

| File | Nội dung |
|---|---|
| `make_notebook.py` | Sinh notebook (sửa code ở đây, rồi `python make_notebook.py`) |
| `helmet_2cls_colab.ipynb` | Notebook để chạy |
| Drive `helmet_2cls/results/label_check.csv` | Kiểm tra nhãn nón theo nguồn và split |
| Drive `helmet_2cls/results/runs.csv`, `state.json` | Kết quả từng run (per-class AP, P, R, phiên bản thư viện, GPU) |

Đã kiểm tra trên máy (không GPU): mọi cell parse được; phần dựng dữ liệu chạy đúng trên một bộ dữ liệu giả 12 lớp:
nhãn 2 lớp chỉ còn id 0/1, `2cls` và `12cls` có cùng tập ảnh train kể cả bản sao RFS, test giữ đủ ảnh ở mọi nhánh,
`2cls_clean` bỏ đúng ảnh nghi thiếu nhãn. **Phần train và đánh giá chưa được chạy thử** (cần GPU).
