# Kế hoạch thực nghiệm: bảng gộp (freeze YOLO26s + Transformer)

Không còn trọng số hay file dự đoán của các run cũ, nên **mọi dòng của bảng gộp được train lại trên Colab**,
với cùng dữ liệu, cùng code chuẩn bị dữ liệu (T4) và cùng phiên bản thư viện. Mỗi run được chấm **hai lần**:

- **Ultralytics `model.val`**: cùng cách chấm với số đã ghi trong tài liệu, dùng để **kiểm tra tái lập**
  (RF-DETR không có cách chấm này);
- **pycocotools** (`scripts/rfdetr_vs_yolo_eval.py::coco_eval`): **một evaluator duy nhất cho bảng gộp**.

## Môi trường (ghim cứng trong `make_colab_notebook.py`)

| | Giá trị |
|---|---|
| Dataset | Kaggle `quocdatlam/ppe-unified-v1fix-v11`, split **v1.1** (train 12.566 / val 3.590 / test 1.795 ảnh) |
| GPU | Colab Tesla T4 15 GB |
| Thư viện | ultralytics 8.4.249, rfdetr 1.13.2, torch 2.14.1+cu130 (Colab) |
| Tái lập | seed 0, `deterministic=True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, test chỉ chạy một lần mỗi run |

## Các run

| Notebook | Dòng của bảng gộp | Container (tài khoản) | Thời gian ước tính trên T4 |
|---|---|---|---|
| `h1_yolo26s_f0` | Baseline (YOLO26s, freeze 0) | `aap-colab` (#1) | ~2 h |
| `h1_yolo26s_f5` → `h1_yolo26s_f11` | Hướng 1, freeze 5 rồi 11 (lần lượt) | `aap-colab-4` (#4) | ~1,9 h + ~1,5 h |
| `h1_yolo26s_f23` | Hướng 1, freeze 23 | `aap-colab-5` (#5) | ~1,2 h |
| `h2_rtdetr-l` | Hướng 2, RT-DETR-L | `aap-colab-2` (#2) | **~7–8 h**, 2–4 session Colab |
| `h2_rfdetr-s` | Hướng 2, RF-DETR-S | `aap-colab-3` (#3) | **~6–9 h**, 2–4 session Colab |

Tất cả chạy song song bằng `run_until_done.sh`: tự chạy lại và resume từ `state.json` và checkpoint
mỗi khi VM Colab bị thu hồi (tối đa 8 lần).

**Ước tính tổng:** khoảng **3,5 giờ** cho toàn bộ hướng 1, và khoảng **8–10 giờ** (có tính thời gian cấp lại
VM) cho hướng 2. Bảng gộp đầy đủ sẵn sàng sau **khoảng 10 giờ**, trừ khi hết quota GPU (khi đó
`run_until_done.sh` chờ 15 phút rồi thử lại).

## Kế hoạch quota (5 tài khoản Colab **free**)

### Ràng buộc đo được (19/12, `colab usage`)

| | Giá trị |
|---|---|
| Số dư compute unit | **0,00** ở cả 5 tài khoản (free tier, không mua) |
| Mức tiêu thụ T4 | 1,32 CU/giờ |
| Giới hạn free | Google **không công bố**: mỗi tài khoản được vài giờ GPU/ngày, rồi VM bị thu hồi hoặc `colab new` thất bại. Một session tối đa 12 h |

**Hệ quả:** phải coi mọi VM là **có thể mất bất cứ lúc nào**. Kế hoạch không được dựa vào việc một session sống đủ lâu.

### Ngân sách GPU (T4, 30 epoch, chưa tính dừng sớm)

| Job | Tốc độ đo | Train | + setup/eval | Tổng |
|---|---|---|---|---|
| `h1_yolo26s_f0` | 3,6 ph/epoch | 1,8 h | 0,2 h | ~2,0 h |
| `h1_yolo26s_f5` | ~3,6 ph/epoch | 1,8 h | 0,2 h | ~2,0 h |
| `h1_yolo26s_f11` | ~2,8 ph/epoch (ước tính) | 1,4 h | 0,2 h | ~1,6 h |
| `h1_yolo26s_f23` | 2,9 ph/epoch | 1,5 h | 0,2 h | ~1,7 h |
| `h2_rtdetr-l` | 14,5 ph/epoch | 7,3 h | 0,3 h | ~7,6 h |
| `h2_rfdetr-s` | ~22 ph/epoch (epoch 0: 20,9 ph + val 1,4 ph) | 11 h | 0,3 h | **~11,3 h** |
| **Tổng** | | | | **~26 GPU-giờ** |

- Dừng sớm (patience 10) có thể bớt một phần, nhưng **không được tính vào kế hoạch**.
- Một session free khó sống đủ 11 h, nên RF-DETR-S **chắc chắn phải chạy nối qua nhiều session**, có thể trên nhiều tài khoản.
- Nếu mỗi tài khoản được khoảng 3–4 h/ngày thì 5 tài khoản cho khoảng 15–20 GPU-giờ/ngày. Toàn bộ ~26 GPU-giờ vì vậy cần **khoảng 1,5–2 ngày**, không phải 10 giờ như ước tính ban đầu.

### Cơ chế để hết quota giữa chừng mà không hỏng run

| Rủi ro | Cách cũ | Cách mới |
|---|---|---|
| VM bị thu hồi giữa epoch | Chỉ sao lưu `last.pt` mỗi 20 phút; với RF-DETR thì **không sao lưu được gì** (`last.ckpt` không được tải về) | Sau **mỗi epoch xong**, tải về cả bộ: `last` + `best` + lịch sử (`results.csv` hoặc `metrics.csv`). Mất tối đa 1 epoch |
| Sao lưu chỉ có `last.pt`, không có `best.pt` | Resume xong thì `best.pt` chỉ còn tính từ các epoch sau khi resume, dẫn tới **chọn sai checkpoint** | Cả bộ được khôi phục vào đúng đường dẫn cũ, nên best-fitness và early stopping tiếp tục đúng |
| File tải về dở dang | Ghi đè bản tốt | Kiểm tra CRC zip / JSON trước, rồi mới đổi tên nguyên khối từ staging |
| Hết quota thì job đứng chờ trên tài khoản đó | `run_until_done.sh` thử lại **cùng tài khoản** mỗi 15 phút | `fleet.sh`: tài khoản hết GPU thì nghỉ 4 h, job **chuyển ngay sang tài khoản khác** và resume từ bộ checkpoint |
| VM chết nhưng `colab exec` treo ("Connection was lost") | Phải kill tay | Tự kill sau 3 lần kiểm tra sống thất bại liên tiếp |
| Mất kết nối nhưng kernel vẫn train | Script tắt VM, **bỏ phí** phần đang train | Tiếp tục theo dõi kernel và sao lưu cho tới khi kernel xong hoặc không còn tiến triển |
| Lỗi code lặp lại | Thử lại 8 lần, đốt quota | Lỗi không phải do quota lặp 3 lần thì job bị dừng (`FAILED`) |
| Run đã đủ epoch / đủ điều kiện dừng sớm nhưng VM mất trước khi eval | Resume, train thêm | Đánh giá ngay `best.pt` đã sao lưu, không train thêm |

Cách resume này là chuẩn của framework:
- Ultralytics: `train(resume=True)` khôi phục optimizer, EMA, `best_fitness` và trạng thái `EarlyStopping`.
- RF-DETR: `resume=last.ckpt` là checkpoint Lightning đầy đủ; best-score được khôi phục khi `output_dir` giữ nguyên.

Vì vậy kết quả resume tương đương một lần chạy liền mạch, chỉ khác ở thứ tự xáo dữ liệu của epoch bị ngắt. Run nào đã từng resume thì có `resumed: true` trong `state.json`.

### Thứ tự chạy (`fleet_jobs.txt`)

1. Bốn run YOLO26s (ngắn, ~2 h mỗi run) chạy trước, để hướng 1 có kết quả sớm nhất.
2. RT-DETR-L và RF-DETR-S dùng phần quota còn lại; tài khoản nào xong job YOLO thì nhận phần tiếp của hai job này.

## Smoke test trên Colab thật (19/12/2026: 3/3 đạt)

2 epoch trên 10% dữ liệu. Chỉ dùng để kiểm tra pipeline, không phải kết quả.

| Notebook | Exit | Train | Biểu đồ PNG | Ghi chú |
|---|---|---|---|---|
| `smoke_all_yolo26s` (freeze 11) | 0 | 1,3 phút | 2 | trainable 45%, tập test v1.1 = 1.795 ảnh / 5.216 box |
| `smoke_all_rtdetr-l` | 0 | 3,4 phút | 2 | mAP còn thấp sau 2 epoch, đúng như dự kiến với DETR |
| `smoke_all_rfdetr-s` | 0 | 5,5 phút | 2 | rfdetr 1.13.2 đọc trực tiếp thư mục YOLO |

⚠️ Ở chế độ smoke, train/val/test chỉ lấy 10% đầu của mỗi split (cùng nguồn ảnh), nên mAP cao của
YOLO và RF-DETR **không có ý nghĩa**.

## Nhật ký chạy

| Thời điểm (UTC) | Sự kiện |
|---|---|
| 19/12 11:40 | Khởi động 5 run song song trên 5 tài khoản (mỗi tài khoản một GPU T4) |
| 19/12 11:41 | `h1_yolo26s_f0`: `colab exec` báo `Connection was lost` ngay ở cell 3 nhưng tiến trình bị treo. Đã kill; `run_until_done.sh` tự tắt session và chạy lại (lần thử 2 lúc 11:46, đang chạy) |
| 19/12 11:45 | Tốc độ đo được: YOLO26s khoảng 3,6 phút/epoch (906 iter), RT-DETR-L khoảng 14,5 phút/epoch (1.812 iter, batch 8). Như vậy 30 epoch: YOLO26s **khoảng 1,9 h**, RT-DETR-L **khoảng 7,5 h** (nếu không dừng sớm) |

| 19/12 12:02 | `h1_yolo26s_f0` mất kết nối lần 2 ở epoch ~4, resume từ `last.pt` (runner cũ, **không có `best.pt`**) |
| 19/12 12:48 | Chuyển sang `fleet.sh`: 5 runner cũ vẫn chạy, nhưng vòng `run_until_done.sh` đã bị dừng; mỗi session có một watcher sao lưu sau từng epoch. Khi session cũ kết thúc, `fleet.sh` tiếp quản bằng `run_colab.sh` mới |

| 19/12 13:43–14:35 | **f23, f5, f0 xong** (đủ 30 epoch) |
| 19/12 ~14:35 | **Lỗi `fleet.sh`:** khi không còn session nào, `colab sessions` in ra dòng `[colab] No active sessions...`, và dòng này bị đọc nhầm thành một session tên `colab`. Kết quả là cả 5 tài khoản bị coi là bận, f11 không được giao. Đã sửa (chỉ đếm các dòng có `\| Hardware:`). Thêm `fleet_supervisor.sh` (tự khởi động lại) và `fleet_restart.sh` |
| 19/12 15:41 | Tài khoản 2 và 3 **hết quota giữa chừng**: VM RT-DETR-L bị thu hồi ở epoch 14, VM RF-DETR-S ở epoch 11. Bộ checkpoint đã sao lưu: RT-DETR-L epoch 13, RF-DETR-S epoch 10 |
| 19/12 17:05 | **Lỗi resume:** `colab upload` từ chối file ≥ ~200 MB (đo được: 100 MB qua, 200 MB lỗi HTTP 400), trong khi `last.ckpt` của RF-DETR nặng 490 MB và checkpoint RT-DETR nặng 315 MB. Đã sửa: file ≥ 95 MB được cắt thành các phần 90 MB kèm sha256; notebook ghép lại và kiểm tra. Đã test với file 490 MB: 6 phần, sha256 khớp |
| 19/12 17:15 | `fleet.sh` chạy lại: f11 lên tài khoản 1. Tài khoản 2 và 3 vẫn hết GPU nên nghỉ 4 h. Một lỗi điều phối làm job bị thử lại trên đúng tài khoản vừa hết quota (do đua thời điểm giữa lock và kết quả); đã sửa, kết quả giờ được ghi trước khi nhả lock. RF-DETR-S chuyển sang tài khoản 4, RT-DETR-L sang tài khoản 5 |
| 19/12 17:26 | **Resume chéo tài khoản thành công:** RT-DETR-L ghép 2×4 phần, khôi phục `last.pt`/`best.pt`/`results.csv`, train tiếp từ **epoch 14/30**. RF-DETR-S ghép 6+2 phần, Lightning báo "Restored all states from last.ckpt" (epoch 11) |

| 19/12 17:22–20:07 | Chạy tiếp trên tài khoản 1/4/5, sao lưu đều từng epoch: f11 đến **epoch 27/30**, RT-DETR-L đến **22/30**, RF-DETR-S đến **16/30**. Lúc 19:16–20:03 cả ba VM lần lượt bị thu hồi (hết quota) |
| 19/12 20:07 → 20/12 02:20 | **Cả 5 tài khoản hết GPU free**: mọi lần `colab new --gpu T4` đều trả HTTP 503. Test CPU runtime trên tài khoản 2 vẫn OK, nên tài khoản không bị khoá, chỉ hết quota GPU |
| 20/12 02:14 | Sửa scheduler: (1) hết GPU lúc cấp phát thì dò lại sau **1 h** thay vì 4 h (cấp phát thất bại không tốn quota); (2) tài khoản đang được runner cấp phát cũng được tính là bận; (3) ưu tiên job còn nhiều GPU nhất (RF-DETR-S → RT-DETR-L → f11); (4) gộp về **một** supervisor (trước đó có lúc chạy trùng 2 bản) |

**Còn lại:** f11 3 epoch (~12 ph), RT-DETR-L 8 epoch (~2,2 h), RF-DETR-S 14 epoch (~5,3 h), tổng **~7,7 GPU-giờ**. Scheduler dò 5 tài khoản mỗi giờ, tự resume, và khi xong tự chạy `compare_with_t4.py --out results/compare` (dòng `FINALIZED` trong `results/fleet.log`).

✅ `h1_yolo26s_f0`: lần resume lúc 12:05 mất `best.pt` của epoch 1–4, nhưng epoch tốt nhất là **23** (val mAP50 0,6694), nên kết quả hợp lệ.

⚠️ (đã kiểm tra) `h1_yolo26s_f0`: lần resume lúc 12:05 mất `best.pt` của epoch 1–4. Nếu `best.pt` không được ghi lại sau resume (không epoch nào vượt best cũ), notebook sẽ chấm `last.pt`. Khi có kết quả, cần kiểm tra trong `results.csv` xem epoch tốt nhất có nằm trong epoch 1–4 không.

Lưu ý vận hành: nếu một run báo `Connection was lost` mà log không chạy tiếp, dùng
`docker exec <container> bash procs.sh` để lấy PID của `colab exec`, rồi `docker exec <container> bash -c 'kill <PID>'`.
`run_until_done.sh` sẽ tự resume.

## Mốc tái lập (`documented_baselines.json`)

| Model | Số đã ghi trong tài liệu (v1.1 test, seed 0) | Evaluator | Ngưỡng "tái lập" |
|---|---|---|---|
| YOLO26s | 0,5791 (2 seed: 0,5804 ± 0,0019) | Ultralytics | ±0,01 |
| RT-DETR-L | 0,5796 | Ultralytics | ±0,01 |
| RF-DETR-S | 0,6151 (Thịnh chấm lại checkpoint T5 của anh Đạt) | pycocotools | ±0,01 |

## Theo dõi và tổng hợp

```powershell
docker exec aap-colab bash fleet_status.sh               # job nào chạy ở đâu, epoch đã sao lưu, tài khoản đang nghỉ
docker exec -d aap-colab bash fleet_supervisor.sh       # khởi động scheduler (tự restart fleet.sh nếu nó chết)
docker exec aap-colab bash fleet_restart.sh              # nạp fleet.sh mới, không đụng tới job đang chạy
docker exec aap-colab bash resume_check.sh h2_rtdetr-l   # lần chạy hiện tại có ghép/khôi phục/resume đúng không
foreach ($c in 'aap-colab','aap-colab-2','aap-colab-3','aap-colab-4','aap-colab-5') { docker exec $c bash usage_all.sh 2>$null }
docker exec aap-colab bash selftest.sh                   # 19 test offline của runner
docker exec aap-colab bash watch.sh 3                    # log mới nhất của mọi run
docker exec -e CHECK_ONLY=1 aap-colab bash run_until_done.sh notebooks/h2_rtdetr-l.ipynb
python colab/compare_with_t4.py --out colab/results/compare   # bảng gộp + bảng kiểm tra tái lập + mọi run
```
