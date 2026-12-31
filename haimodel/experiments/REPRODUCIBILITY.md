# Checklist tái lập kết quả (áp cho mọi thí nghiệm trong `experiments/`)

Giới hạn cần biết: **dữ liệu, tập con, thứ tự file, fold** giống hệt từng bit ở mọi máy. **Train trên GPU** chỉ gần như
giống hệt khi cùng loại GPU và cùng phiên bản thư viện/driver; khác GPU, CUDA hay cuDNN thì lệch nhỏ (cỡ nhiễu seed,
khoảng 0,003 mAP50 theo 2 seed của anh Đạt trên v1.1). Không hứa bằng từng bit; dùng dung sai khi so.

## 1. Trong code
- [ ] Mọi seed khai báo một chỗ: `SEEDS = {"data", "train", "hpo", "fold"}` trong cell SEED (`repro_seed.py`).
- [ ] Mọi chỗ ngẫu nhiên dùng `rng(name)` (seed từ sha256, không dùng `hash()` của Python, không dùng `random` toàn cục).
- [ ] Danh sách đầu vào luôn `sorted` trước khi xáo hoặc lấy mẫu (thứ tự `os.listdir` khác nhau giữa các máy).
- [ ] Lấy mẫu: đơn giản `sample_simple`, phân tầng `sample_stratified`, theo cụm/nhóm `sample_cluster` (theo `group_v11`).
- [ ] Chia fold: `group_kfold` theo nhóm (seed `SEEDS["fold"]`), không nhóm nào nằm ở 2 fold.
- [ ] Tìm siêu tham số (nếu có): sampler nhận `SEEDS["hpo"]` (vd Optuna `TPESampler(seed=...)`).
- [ ] Trước mỗi run: `set_seed(seed)` (random, numpy, torch, mọi GPU, cuDNN tất định) và `CUBLAS_WORKSPACE_CONFIG`.
- [ ] Train: Ultralytics `seed=`, `deterministic=True`, `workers=WORKERS`; RF-DETR `seed=`, `num_workers=WORKERS`.
- [ ] Không sửa dataset tại chỗ: mọi biến đổi (lọc nhãn, RFS, tập con) ghi ra thư mục mới.

## 2. Trước khi chạy
- [ ] Pin thư viện: `ultralytics==8.4.249`, `rfdetr==1.13.2` (đã có trong cell cài đặt).
- [ ] Cùng dataset: `quocdatlam/ppe-unified-v1fix-v11`, thư mục `v1.1/` (sha256 `manifest.csv` được ghi lại để đối chiếu).
- [ ] Cùng loại GPU: **T4** (`--accelerator NvidiaTeslaT4`).
- [ ] Kaggle: Settings > Environment > **Pin to original environment** khi chạy lại (cần kiểm tra trên giao diện).
- [ ] Chạy thử `QUICK_TEST = True` trước; xoá output chạy thử trước khi chạy thật.

## 3. Sau khi chạy (mỗi lần)
- [ ] Giữ `results/repro.json`: sha256 danh sách ảnh từng split/tập con, sha256 dataset, sha256 trọng số pretrained,
      phiên bản python/torch/CUDA/cuDNN/thư viện, GPU, `SEEDS`.
- [ ] Giữ `state.json`, `results/runs.csv`, `best.pt`/`checkpoint_best_*.pth`.

## 4. So hai lần chạy
- [ ] `python experiments/repro_compare.py A/results/repro.json B/results/repro.json A/results/runs.csv B/results/runs.csv`
- [ ] `data` và `seeds` phải khớp tuyệt đối (FAIL nếu khác: không cùng dữ liệu, không so được).
- [ ] `weights`/`env` khác chỉ cảnh báo, nhưng phải ghi lại vì giải thích được lệch số.
- [ ] Chỉ số lệch ≤ 0,005 AP50 (mặc định `--tol`) mới coi là tái lập được trên cùng loại GPU.
- [ ] Với 1 seed: chênh lệch giữa hai **cấu hình** < 0,01 không đủ để kết luận; cần thêm seed.

## 5. Chưa kiểm chứng
- Mức lệch thực tế khi chạy lại cùng notebook trên cùng loại T4: chưa đo. Việc cần làm: chạy bản QUICK_TEST 2 lần,
  so bằng `repro_compare.py`, ghi kết quả vào đây.
- Kernel `helmet-2cls-vs-12cls` version 1 chạy **trước** khi có cell SEED (đã có seed 0 + `deterministic=True`, chưa
  cố định `workers`, chưa ghi `repro.json`).
