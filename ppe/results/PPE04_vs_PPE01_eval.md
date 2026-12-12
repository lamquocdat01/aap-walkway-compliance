# So sánh model PPE: `yolo26s_PPE_04.pt` (mới, đồ án/bài báo) vs `yolo26s_PPE_01.pt` (đang dùng trên AAP)

Ngày đo: 03/09/2026 · ultralytics 8.4.138, CPU, imgsz 640, conf mặc định val (0.001), YOLO26 NMS-free.
Tập test: **PPE-Unified v1 (resplit) / test — 1.795 ảnh, 5.114 box**, đúng split public trên Kaggle và dùng trong báo cáo v3.6 / bài báo.
Kết quả PPE_04 tái lập **đúng số trong báo cáo** (Bảng 6.8, seed 2: mAP@50 0,7944 / mAP@50-95 0,4851).

## 1. Hai model là gì

| | PPE_01 (đang dùng) | PPE_04 (mới) |
|---|---|---|
| File | `ai_engine/models/yolo26s_PPE_01.pt` (+ .onnx) | `ai_engine/models/yolo26s_PPE_04.pt` (copy từ E4 `e4_seed2/weights/best.pt`) |
| Kiến trúc / tham số | YOLO26s, 9,95M | YOLO26s, 9,96M (giống nhau → latency giống nhau) |
| Dữ liệu train | `PPE-Detection-5` = nguồn C (mohamed-traore v5, Roboflow) — **dataset LEAKY** (augment trước khi split, ×3–×16) | **PPE-Unified v1**: 3 nguồn A+B+C, 12.566 ảnh train, split group-aware chống leakage, kiểm định 8/8 |
| Epochs / ngày | 50 ep, 10/02/2026 | 30 ep, seed 2, 02/08/2026 (protocol E4 = bảng chính) |
| Lớp | 8: `0 glove, 1 goggles, 2 helmet, 3 mask, 4 no_glove, 5 no_goggles, 6 no_helmet, 7 no_mask` | 12: `0 helmet, 1 no_helmet, 2 vest, 3 no_vest, 4 gloves, 5 no_gloves, 6 goggles, 7 no_goggles, 8 boots, 9 no_boots, 10 mask, 11 no_mask` |
| Val mAP@50 lúc train (ghi trong checkpoint) | 0,9455 — nhưng trên val leaky của nguồn C | 0,8169 (val sạch) |

Các file khác trong `models/`: `yolo26s_PPE_02.pt`, `yolo26s_PPE_03.pt`, `PPE_03.pt` đo được **mAP@50 = 0,000** trên cùng tập test (training collapse; PPE_02 đã từng đo 0% trên SHEL5K trong `docs/archive/mAP_report_Q1.md`) → không dùng được.

## 2. Kết quả trên PPE-Unified v1 test (1.795 ảnh)

### 2.1 Tổng thể

| Model | Lớp đánh giá | mAP@50 | mAP@50-95 | P | R |
|---|---|---|---|---|---|
| PPE_04 | 12 lớp (đầy đủ) | 0,7944 | 0,4851 | 0,776 | 0,738 |
| **PPE_04** | **8 lớp chung với PPE_01** | **0,8972** | **0,5319** | | |
| PPE_01 | 8 lớp (label vest/boots bị bỏ) | 0,7959 | 0,4904 | 0,844 | 0,793 |

Trên cùng 8 lớp, PPE_04 hơn PPE_01 **+10,1 điểm mAP@50** (0,897 vs 0,796). Con số 12 lớp của PPE_04 (0,794) thấp hơn chỉ vì phải gánh thêm `no_vest` (0,54) và `no_boots` (4 box test, ≈0) — hai lớp PPE_01 không hề có.

### 2.2 Theo lớp (AP@50)

| Lớp | PPE_01 | PPE_04 | Chênh |
|---|---|---|---|
| helmet | 0,728 | **0,950** | +0,222 |
| no_helmet | 0,742 | **0,930** | +0,188 |
| gloves | **0,860** | 0,830 | −0,031 |
| no_gloves | **0,945** | 0,862 | −0,084 |
| goggles | 0,725 | **0,898** | +0,173 |
| no_goggles | 0,694 | **0,816** | +0,122 |
| mask | 0,897 | **0,928** | +0,031 |
| no_mask | 0,775 | **0,964** | +0,189 |
| vest / no_vest | — | 0,903 / 0,538 | chỉ PPE_04 |
| boots / no_boots | — | 0,907 / 0,007 | chỉ PPE_04 |

### 2.3 Theo nguồn ảnh — giải thích vì sao

| Nguồn test | Ảnh | PPE_01 mAP@50 | PPE_04 mAP@50 | helmet / no_helmet (01 → 04) |
|---|---|---|---|---|
| A — Hard Hat v2 (công trường, mũ bảo hộ) | 255 | 0,650 | **0,948** | 0,674 / 0,626 → **0,966 / 0,930** |
| B — testcasque (vest/boots, ảnh khó) | 358 | 0,146 | **0,525** | 0,826 / 0,038 → 0,889 / **0,503** |
| C — mohamed-traore (nhà máy, cận cảnh) | 1.182 | **0,977** | 0,935 | 0,981 / 0,981 → 0,951 / 0,973 |

PPE_01 chỉ thắng ở nguồn C — chính là dataset nó được train (50 epochs, và vì nguồn C leaky nên nhiều ảnh test ở đây là biến thể augment của ảnh train của PPE_01; báo cáo E2 đo mức thổi phồng do leakage nguồn C ≈ +4 điểm). Ra khỏi nguồn C, PPE_01 sụt mạnh: nguồn A (đúng loại ảnh công trường/mũ bảo hộ mà HelmetChecker cần) chỉ 0,65, nguồn B gần như không nhận `no_helmet` (0,04).

## 3. Kiểm tra ngoài phân phối — SH17 (300 ảnh Pexels, resize cạnh dài 1280, 4 lớp)

| Model | mAP@50 | helmet | gloves | mask | vest |
|---|---|---|---|---|---|
| PPE_01 | 0,128 (3 lớp) | 0,376 | 0,000 | 0,008 | — |
| PPE_04 | 0,172 (4 lớp) | **0,443** | 0,040 | 0,003 | 0,203 |

Cả hai đều yếu khi đổi miền ảnh (đúng như kết luận E3 của báo cáo: bắt buộc fine-tune trên ảnh camera thật), nhưng PPE_04 vẫn nhỉnh hơn ở `helmet`. Lưu ý đây là protocol riêng của lần đo này (ảnh đã resize), không so trực tiếp với số E3.

## 4. Kết luận

- **PPE_04 tốt hơn PPE_01** cho mục đích AAP: +22 điểm AP `helmet`, +19 điểm `no_helmet` trên test sạch; tổng quát hóa qua 3 nguồn thay vì học thuộc 1 nguồn; thêm được `vest/no_vest`, `boots/no_boots`; không tốn thêm latency (cùng YOLO26s).
- PPE_01 chỉ hơn ở `gloves/no_gloves` (−3/−8 điểm) và ở nguồn C — nhưng phần lớn lợi thế đó là leakage.
- Sự khác biệt đúng như anh nói: PPE_04 build và test bài bản (split group-aware, HPO trên val, test chạm 1 lần, 4 seed ±0,24, 8 thí nghiệm kiểm chứng); PPE_01 train nhanh trên 1 dataset Roboflow bị leak nên val 0,95 là ảo.

## 5. Việc cần làm khi đổi sang PPE_04 trên AAP (chưa làm, chỉ liệt kê)

1. **Remap class id**: `HelmetChecker` hard-code `2 = helmet`, `6 = no_helmet` và `head_proxies` theo tên; với PPE_04 phải đọc `model.names` và map theo tên (`helmet`→0, `no_helmet`→1, `goggles`→6, `no_goggles`→7, `mask`→10, `no_mask`→11). Nếu giữ id cũ, model mới sẽ coi `vest`(2) là helmet và `goggles`(6) là no_helmet → sai hoàn toàn.
2. Per-class conf `{2: 0.30, 6: 0.15}` cũng phải chuyển theo id mới; nên calibrate lại bằng `tools/threshold_analysis.py`.
3. Export `.onnx` / `.engine` (Jetson TensorRT) từ `yolo26s_PPE_04.pt`, đặt `MODEL_PPE_PATH` trong `ai_engine/.env`.
4. Chạy lại Layer 2 (Production.mp4 FAR = 0, PPE_Check.mp4 recall) trước khi bật prod — helmet_benchmark A1 (head-crop explicit no_helmet) đang tune trên PPE_01.
5. Có thể thu gọn hoặc xóa `yolo26s_PPE_02/03`, `PPE_03` (mAP = 0).

Ảnh so sánh trực quan: `ppe04_vs_ppe01_viz.jpg` (trái PPE_01, phải PPE_04; 2 ảnh mỗi nguồn A/B/C + 4 ảnh SH17). Số liệu thô: `ppe04_vs_ppe01_eval.json`.
