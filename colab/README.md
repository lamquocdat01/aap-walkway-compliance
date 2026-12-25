# Colab: chạy lại thí nghiệm PPE-Unified (T4) và so sánh với model mới

Thư mục này dùng để **chạy lại thí nghiệm T4 trên dataset có sẵn** (PPE-Unified v1-fix và v1.1), dùng
GPU của Google Colab điều khiển từ máy local qua [Google Colab CLI](https://github.com/googlecolab/google-colab-cli).
Kết quả mới được đặt cạnh kết quả cũ chạy trên Kaggle (`../ppe/benchmark/results/t4/`). Có thể chạy lại
đúng model cũ (YOLO26s, RT-DETR-L) để kiểm tra tái lập, hoặc thêm một model Transformer mới để so sánh.

> Thư mục này chỉ chứa code chạy thí nghiệm. Không đặt token, dataset hay trọng số model ở đây
> (xem `.gitignore`).

## 1. Thí nghiệm cần tái lập

| | Giá trị (giữ nguyên khi chạy lại) | Nguồn |
|---|---|---|
| Dataset | Kaggle `ppe-unified-v1fix-v11`, 2 thư mục `v1fix/` và `v1.1/` (cùng ảnh, cùng nhãn đã sửa, chỉ khác split). v1-fix test = 1.795 ảnh / 5.114 box (notebook tự kiểm tra) | `../ppe/README.md`, DOI 10.34740/KAGGLE/DSV/21512695 |
| Chuẩn bị dữ liệu | Repeat-factor sampling chỉ trên train (t = 0,15, cap 4) | cell `DATA` của `../ppe/benchmark/kaggle/make_t4_notebooks.py` — **import nguyên văn, không chép** |
| Huấn luyện | 30 epoch, 640 px, patience 10, chọn checkpoint `best.pt` theo val | như trên |
| Đánh giá | Ultralytics `model.val` trên val và test (test chỉ chạy một lần mỗi run) | như trên |
| HP cũ | YOLO26s: batch 16, optimizer auto, lr0 0,01 · RT-DETR-L: batch 8, AdamW, lr0 1e-4 | `results/summary_0*.csv` (HPO E1) |

Kết quả cũ (mAP@50 test, mean qua các seed):

| Model | v1fix | v1.1 | Thời gian train / run (Kaggle) |
|---|---|---|---|
| YOLO26s (seed 0,1) | 0,8001 ± 0,0020 | 0,5804 ± 0,0019 | ~120 phút |
| RT-DETR-L (seed 0) | 0,7901 | 0,5796 | ~470–500 phút |

Bảng đầy đủ, có AP từng lớp: `python colab/compare_with_t4.py`.

## 2. Các file

| File | Vai trò |
|---|---|
| `make_colab_notebook.py` | Sinh notebook Colab cho **một** model: `notebooks/<tag>.ipynb`. Có sẵn preset `yolo26s`, `rtdetr-l`; model khác thì truyền `--family/--weights` cùng các HP |
| `run_colab.sh` | Chạy trong container: cấp phát GPU → upload token và checkpoint resume → `colab exec` → tải kết quả → **luôn `colab stop`** |
| `compare_with_t4.py` | Gộp `results/<tag>/state.json` với `../ppe/benchmark/results/t4/*/state.json` thành bảng so sánh (Markdown/JSON) |
| `Dockerfile.colab-cli` | Image chứa `google-colab-cli==0.8.1` (CLI chỉ chạy trên Linux/macOS) |
| `notebooks/` | Notebook sinh ra và `*_output.ipynb` (output do `colab exec` ghi) |
| `results/<tag>/` | Kết quả tải về: `state.json`, `*_runs.csv`, `*_summary.csv`, `*_ap50_per_class.csv`, `*_results.csv` (lịch sử từng epoch), `*_best.pt` (bị ignore) và `resume/` |

Muốn sửa notebook thì sửa generator, rồi sinh lại. Không sửa tay file `.ipynb`.

## 3. Setup (một lần)

```powershell
# Docker Desktop phải đang chạy
docker build -t colab-cli -f colab/Dockerfile.colab-cli colab

docker run -d --name colab-cli `
  -v "D:/CODE/aap-walkway-compliance/colab:/workspace" `
  -v "D:/CODE/aap-walkway-compliance/colab/colab-cli-config:/root/.config/colab-cli" `
  colab-cli

docker exec colab-cli colab version
docker exec colab-cli colab sessions      # lần đầu: in ra URL + hỏi authorization code
```

- Credential **không còn bake vào image** nữa. Mỗi container mount một thư mục `colab-cli-config*/`,
  nên image chia sẻ được mà không lộ token. Đổi tài khoản thì chỉ cần thay thư mục mount.
- Nếu `colab sessions` báo 401 (token cũ hết hạn hoặc đã bị thu hồi), chạy lệnh đó với `-it` rồi đăng nhập lại:
  `docker exec -it colab-cli colab sessions`.
- **Fleet nhiều tài khoản** (chạy song song nhiều notebook): mỗi container dùng một tài khoản và một thư mục config riêng:
  ```powershell
  docker run -d --name colab-cli-2 `
    -v "D:/CODE/aap-walkway-compliance/colab:/workspace" `
    -v "D:/CODE/aap-walkway-compliance/colab/colab-cli-config-2:/root/.config/colab-cli" colab-cli
  ```
  Không chạy cùng một notebook từ hai container cùng lúc, vì cả hai sẽ ghi đè cùng `*_output.ipynb` và `results/<tag>/`.
- **5 tài khoản Colab là của 5 người trong nhóm nghiên cứu**, không phải một người tạo nhiều tài khoản: tài khoản 1
  (`aap-colab`, `colab-cli-config/`) là của chủ máy này; tài khoản 2–5 (`aap-colab-2` … `aap-colab-5`,
  `colab-cli-config-2/` … `-5/`) là của 4 thành viên cùng làm thực nghiệm. Theo chủ máy (25/12/2026), AI/agent chạy
  thực nghiệm của nhóm được dùng cả 5 tài khoản qua `fleet.sh`.

### Credential Kaggle

Notebook tải dataset bằng Kaggle API. Token lưu trong file `.kaggle_secrets/kaggle_api_token.txt`
(đã ignore). `run_colab.sh` upload file này lên `/content/kaggle_api_token.txt` ở mỗi session mới, vì VM mới
có ổ đĩa trống. **Không bao giờ** chép token vào notebook.

## 4. Quy trình chạy

**Bước 1: smoke test** (2 epoch trên 10% dữ liệu, khoảng 10–15 phút; kiểm tra toàn pipeline trước khi tốn quota):
```powershell
python colab/make_colab_notebook.py --tag smoke_yolo26s --model yolo26s --variants v1.1 --quick
docker exec colab-cli bash run_colab.sh notebooks/smoke_yolo26s.ipynb
```

**Bước 2: tái lập baseline cũ trên Colab.** Bước này cho biết riêng việc đổi nền tảng (Kaggle → Colab,
phiên bản ultralytics/torch mới) làm số liệu lệch bao nhiêu, *trước khi* so model mới:
```powershell
python colab/make_colab_notebook.py --tag c1_yolo26s --model yolo26s --variants v1.1 --seeds 0
docker exec colab-cli bash run_colab.sh notebooks/c1_yolo26s.ipynb
```

**Bước 3: model Transformer mới** (chưa chọn). Mọi detector Ultralytics đều chạy được ngay, ví dụ:
```powershell
python colab/make_colab_notebook.py --tag c2_rtdetr-x --model rtdetr-x --family rtdetr `
  --weights rtdetr-x.pt --batch 4 --optimizer AdamW --lr0 1e-4 --variants v1.1 --seeds 0
docker exec colab-cli bash run_colab.sh notebooks/c2_rtdetr-x.ipynb
```
Detector không thuộc Ultralytics (RF-DETR, D-FINE, …) cần một cell train riêng. Với RF-DETR, repo đã có
`../ppe/benchmark/kaggle/make_t5_rfdetr_notebooks.py` và evaluator pycocotools chung
(`../ppe/benchmark/scripts/rfdetr_vs_yolo_eval.py`). Không đặt mAP của pycocotools cạnh mAP của
Ultralytics `model.val` mà không ghi rõ: hai evaluator tính khác nhau.

**Bước 4: so sánh:**
```powershell
python colab/compare_with_t4.py --out colab/results/compare
```
Bảng có một dòng cho mỗi (nguồn, model, variant): t4 (Kaggle) và `colab:<tag>`, mean ± std qua các seed, cộng AP
từng lớp. Run có `quick_test` bị loại tự động.

### Hướng 1 của thầy: freeze layer YOLO26s

YOLO26s có 24 module, đánh số 0–23. Ultralytics `freeze=N` khoá N module đầu tiên. Phần trăm là tỉ lệ
tham số bị khoá, đo trên `yolo26s.yaml`:

| `--freeze` | Phần bị khoá | % tham số khoá |
|---|---|---|
| 0 | không khoá (baseline = T4 cũ) | 0% |
| 5 | stem + P2/P3 (module 0–4) | ~3% |
| 11 | toàn bộ backbone (module 0–10, tới hết C2PSA) | ~54% |
| 23 | backbone + neck, chỉ train head Detect (module 23) | ~90% |

```powershell
foreach ($f in 0,5,11,23) { python colab/make_colab_notebook.py --tag h1_yolo26s_f$f --model yolo26s --freeze $f --variants v1.1 --seeds 0 }
docker exec colab-cli   bash run_colab.sh notebooks/h1_yolo26s_f11.ipynb   # mỗi notebook một container, chạy song song
```
Khoá càng nhiều thì train càng nhanh, nhưng mAP có thể giảm. Đây chính là đánh đổi cần báo cáo.

### Biến môi trường của `run_colab.sh`

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `GPU` | `T4` | `colab new --gpu`; để rỗng (`-e GPU=`) thì chạy CPU |
| `EXEC_TIMEOUT` | `3600` | Số giây **không có output** trước khi `colab exec` báo lỗi (0 = không giới hạn) |
| `SYNC_MIN` | `20` | Chu kỳ (phút) tải `state.json` và `last.pt` của run đang chạy về local |
| `SESSION` | tên notebook | Tên session Colab |

Ví dụ: `docker exec -e SYNC_MIN=10 colab-cli bash run_colab.sh notebooks/c1_yolo26s.ipynb`

## 5. Session bị ngắt và resume

GPU T4 free của Colab **không bảo đảm thời gian sống**: session có thể bị thu hồi sau vài giờ. Một run
RT-DETR-L đã tốn khoảng 8 giờ trên Kaggle. Vì vậy quy trình được thiết kế để chạy tiếp được:

1. Notebook ghi `state.json` sau mỗi run và ghi `CURRENT_RUN.txt` (tên run cùng đường dẫn `last.pt`) trong lúc train.
2. `run_colab.sh` tải hai file đó cùng `last.pt` về `results/<tag>/` sau mỗi `SYNC_MIN` phút.
3. **Chạy lại đúng lệnh cũ** thì script upload `state.json` và `resume/*_last.pt` lên session mới. Run đã xong được
   bỏ qua; run dở thì tiếp tục bằng `train(resume=True)`. Mỗi lần bị ngắt, tối đa mất `SYNC_MIN` phút train.
4. `colab stop` nằm trong `trap EXIT`, nên luôn chạy kể cả khi exec lỗi hoặc bạn nhấn Ctrl+C. Nếu chính `stop`
   thất bại, kiểm tra bằng `docker exec colab-cli colab sessions`.

Ngưỡng 20 phút cho mỗi notebook: một run đầy đủ (30 epoch) chắc chắn vượt ngưỡng này (YOLO26s khoảng 2 giờ,
RT-DETR khoảng 8 giờ trên T4). **Phải ghi rõ thời gian dự kiến vào log trước khi chạy.** Chỉ smoke test là nằm trong 20 phút.

## 6. Đọc kết quả (bắt buộc trước khi báo "xong")

- `colab exec` chỉ ghi `notebooks/<tag>_output.ipynb` **khi kết thúc**. Nếu exec lỗi, nó dừng ở cell lỗi nhưng vẫn ghi file.
- Mã thoát khác 0 nghĩa là có cell lỗi. Đọc traceback trong `*_output.ipynb`.
- Cell biểu đồ (loss và metric theo epoch, AP@50 từng lớp) phải có output `image/png` thật trong `*_output.ipynb`.
  Một cell chạy không traceback chưa chắc đã có ảnh.
- Số liệu chính thức lấy từ `results/<tag>/state.json`, không lấy từ log text.

## 7. Lỗi đã gặp

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `jupyter_kernel_client has no attribute 'KernelClient'` | Lỗi của bản 0.6.0, đã sửa ở 0.7.0. Image ghim 0.8.1 nên không cần ghim `jupyter_kernel_client` nữa |
| `TimeoutError: Timeout waiting for output` | Từ 0.8 trở đi, `--timeout` là giới hạn **im lặng**, không phải tổng thời gian. Train in log mỗi epoch nên `EXEC_TIMEOUT=3600` là đủ; với cell tải dataset lớn cũng vậy |
| `colab upload` → `500 Internal Server Error` | Remote path nằm trong thư mục chưa tồn tại. Script chỉ upload vào đường dẫn phẳng `/content/<file>` |
| `Local file ... not found` | Đường dẫn local tính từ `/workspace` (= `colab/`), không tính từ gốc repo |
| Git Bash biến `/workspace` thành `C:/Program Files/Git/workspace` | Thêm `MSYS_NO_PATHCONV=1` trước `docker exec`, hoặc dùng PowerShell |
| `bash\r: No such file` | `run_colab.sh` bị checkout với CRLF. `colab/.gitattributes` ép LF; sửa nhanh: `git add --renormalize colab` |

## 8. Bảo mật

- Credential các tài khoản Google (`colab-cli-config*/token.json`) và **log debug của CLI bản cũ**
  (`colab-cli-config-*/colab.log`, có chứa bearer token) đã được ignore. Không commit chúng.
  Các thư mục này từng nằm trong repo cũ (`odoo-ltdungrs`), nên nếu repo đó từng được push thì nên thu hồi
  quyền truy cập của CLI trong Google Account rồi đăng nhập lại.
- Container `colab-cli` độc lập, không có trong `../docker-compose.yml` của dịch vụ Walkway.
