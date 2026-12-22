# Bằng chứng: notebook đã chạy trên Kaggle

| Notebook (có output) | Kernel | Thời gian chạy (UTC) | Kết quả ở |
|---|---|---|---|
| `helmet-2cls-vs-12cls_output.ipynb` | `haihoang1999/helmet-2cls-vs-12cls` | 21/12 04:38 – 09:20 | `../helmet_2cls/` |
| `tvy-c-yolo26l-full_output.ipynb` | `haihoang1999/tvy-c-yolo26l-full` | 21/12 06:47 – 13:13 | `../tvy_c_yolo26l_full/` |
| `tvy-a-ultra-lowdata_output.ipynb` | `haihoang1999/tvy-a-ultra-lowdata` | 21/12 10:59 – 21:37 | `../tvy_a_ultra_lowdata/` |
| `helmet-2cls-musgd_output.ipynb` | `haihoang1999/helmet-2cls-musgd` | 21/12 16:44 – 19:43 | `../helmet_2cls_musgd/` |
| `tvy-b-rfdetr-lowdata_v4_output.ipynb` | chạy trên tài khoản Kaggle của một thành viên khác | 22/12 05:49 – 09:02 | chỉ có trong notebook (chưa có `state.json`) |
| `tvy-b-rfdetr-lowdata_v3_LOI.ipynb` + `.log` | `haihoang1999/tvy-b-rfdetr-lowdata` | 21/12 | **Run lỗi**, không có kết quả; notebook chỉ có code, giữ để truy vết |

- Các notebook `_output` tải từ web Kaggle (Download .ipynb) ngày 22/12/2026, giữ nguyên, không chỉnh sửa. Kernel đang để private.
- Thời gian chạy lấy từ metadata `papermill` do Kaggle ghi trong notebook.
- Đã kiểm: code trong notebook trùng với bản Kaggle trả qua API; chỉ số của 16 dòng kết quả trùng với `state.json`.
- Riêng `tvy-b-rfdetr-lowdata_v4_output.ipynb`: code trùng với `../../transformer_vs_yolo/kaggle/tvy-b-rfdetr-lowdata/`; chưa đối chiếu được với `state.json`.
- Kiểm tra file không bị đổi, chạy tại `experiments/results/`: `sha256sum -c evidence/SHA256SUMS.txt`
