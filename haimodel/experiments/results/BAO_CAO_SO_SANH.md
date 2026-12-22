# Báo cáo so sánh kết quả: phát hiện nón bảo hộ (helmet / no_helmet)

Cập nhật 22/12/2026. Dataset PPE-Unified v1.1, test 1.795 ảnh, GPU Tesla T4, **mỗi cấu hình 1 seed (seed 0)**.

## 1. Tóm tắt

| Câu hỏi | Kết quả chính | Kết luận |
|---|---|---|
| Train 2 lớp có hơn 12 lớp không? | mAP50 nón 0,9058 so với 0,8999 (+0,0059) | Ngang nhau |
| MuSGD có hơn AdamW không? | 0,9017 so với 0,9058 (−0,0041) | Ngang nhau |
| A: ít dữ liệu, YOLO hay RT-DETR-L? | 2.000 ảnh: YOLO26s 0,7978, RT-DETR-L 0,7029. 5.822 ảnh: 0,8332 và 0,7924 | YOLO hơn ở cả hai mốc |
| A: freeze có giúp khi ít dữ liệu không? | Freeze 5 và 11 đều không cao hơn bản không freeze | Không |
| B: RF-DETR-S khi ít dữ liệu? | Chưa có | **Đang chạy** |
| C: YOLO to hơn có đuổi kịp RF-DETR-S không? | mAP50 12 lớp: YOLO26l 0,5764, RF-DETR-S 0,6315 | Không |
| Số của anh Đạt có tái lập được không? | Chưa có | **Đang chạy** |

**Khuyến nghị tạm thời cho nhà máy:** dùng YOLO26s train trên toàn bộ dữ liệu. Bản 2 lớp và 12 lớp bắt nón ngang nhau, nên
chọn theo nhu cầu có cần các lớp PPE khác không. Chưa chốt cho tới khi có kết quả B và thử trên ảnh camera nhà máy.

## 2. Cách đọc số

- **Hai bộ chấm khác nhau, không trộn số giữa hai nhóm.** Mục 3 và 4 chấm bằng Ultralytics; mục 5 và 6 chấm bằng pycocotools.
  Cùng một file trọng số vẫn ra số hơi khác:

| Trọng số | Ultralytics: helmet / no_helmet / mAP50 | pycocotools: helmet / no_helmet / mAP50 |
|---|---|---|
| YOLO26s 2 lớp | 0,9011 / 0,9104 / 0,9058 | 0,9123 / 0,9037 / 0,9080 |
| YOLO26s 12 lớp | 0,8957 / 0,9041 / 0,8999 | 0,9023 / 0,8921 / 0,8972 |

- **Chênh dưới khoảng 0,01 mAP50 coi như ngang nhau**, vì mới có 1 seed.
- mAP50 của bài 2 lớp (khoảng 0,9) và 12 lớp (khoảng 0,58) là hai thước đo khác nhau, không so trực tiếp.
- Latency ở mục 5 và 6 gồm cả tiền và hậu xử lý; "suy luận" ở mục 3 và 4 chỉ tính phần model.

## 3. YOLO26s: 2 lớp so với 12 lớp

Cùng ảnh train (12.566 ảnh + 1.923 bản sao RFS), cùng siêu tham số, chỉ khác tập nhãn. Δ = 2 lớp − 12 lớp.

| Chỉ số (test) | 12 lớp | 2 lớp | Δ |
|---|---|---|---|
| AP50 `helmet` | 0,8957 | 0,9011 | +0,0054 |
| AP50 `no_helmet` | 0,9041 | 0,9104 | +0,0063 |
| **mAP50 (2 lớp nón)** | **0,8999** | **0,9058** | **+0,0059** |
| AP50-95 `helmet` | 0,3991 | 0,4200 | +0,0209 |
| AP50-95 `no_helmet` | 0,4933 | 0,5048 | +0,0115 |
| mAP50-95 (2 lớp nón) | 0,4462 | 0,4624 | +0,0162 |
| Precision / Recall `helmet` | 0,819 / 0,924 | 0,881 / 0,869 | |
| Precision / Recall `no_helmet` | 0,755 / 0,932 | 0,793 / 0,889 | |
| Thời gian train (phút) | 122,2 | 119,0 | |
| Suy luận (ms/ảnh, chỉ model) | 12,0 | 11,9 | |

- **Ngang nhau** theo luật đặt trước khi chạy (trung bình hai lớp lệch trong ±0,01).
- mAP50-95 của bản 2 lớp cao hơn 0,0162, gợi ý box khít hơn, nhưng 1 seed chưa đủ để kết luận.
- Đừng so Precision / Recall giữa hai cột: Ultralytics chọn ngưỡng confidence theo F1 trung bình của mọi lớp, nên hai model
  đang ở hai ngưỡng khác nhau.
- Chấm bằng pycocotools thì chênh là +0,0108, sát ngưỡng 0,01. Nên chạy thêm seed 1.

## 4. Optimizer: MuSGD so với AdamW (YOLO26s, 2 lớp)

`optimizer=auto` với 30 epoch thực tế chọn AdamW, nên thử ép MuSGD (lr0 0,01). Δ = MuSGD − AdamW.

| Chỉ số (test) | AdamW (auto) | MuSGD | Δ |
|---|---|---|---|
| AP50 `helmet` | 0,9011 | 0,8970 | −0,0041 |
| AP50 `no_helmet` | 0,9104 | 0,9064 | −0,0040 |
| **mAP50 (2 lớp nón)** | **0,9058** | **0,9017** | **−0,0041** |
| AP50-95 `helmet` | 0,4200 | 0,4063 | −0,0137 |
| AP50-95 `no_helmet` | 0,5048 | 0,5027 | −0,0021 |
| mAP50-95 (2 lớp nón) | 0,4624 | 0,4545 | −0,0079 |
| Precision / Recall `helmet` | 0,881 / 0,869 | 0,883 / 0,874 | |
| Precision / Recall `no_helmet` | 0,793 / 0,889 | 0,804 / 0,895 | |
| Thời gian train (phút) | 119,0 | 139,9 | |
| Suy luận (ms/ảnh, chỉ model) | 11,9 | 13,3 | |

- **Ngang nhau.** Không có lý do đổi khỏi mặc định.

## 5. Thí nghiệm A: ít dữ liệu, 2 lớp

30 epoch, ảnh 640, chấm trên toàn bộ 1.795 ảnh test bằng pycocotools.

### 5.1 Train 2.000 ảnh

| Model | Tham số (triệu) | helmet AP50 | no_helmet AP50 | **mAP50** | Δ so với YOLO26s | mAP50-95 | Train (phút) | Latency (ms) | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s | 10,0 | 0,8364 | 0,7592 | 0,7978 | mốc | 0,3893 | 20,0 | 16,9 | 27/30 |
| YOLO26s, freeze 5 | 10,0 | 0,8600 | 0,7314 | 0,7957 | −0,0021 | 0,3859 | 16,8 | 16,9 | 29/30 |
| YOLO26s, freeze 11 | 10,0 | 0,8508 | 0,7302 | 0,7905 | −0,0073 | 0,3831 | 15,0 | 16,7 | 30/30 |
| YOLO26l | 26,2 | 0,8502 | 0,7964 | **0,8233** | +0,0255 | 0,4098 | 49,5 | 48,2 | 29/30 |
| RT-DETR-L | 32,8 | 0,7947 | 0,6111 | 0,7029 | −0,0949 | 0,3399 | 70,5 | 67,2 | 29/30 |

### 5.2 Train 5.822 ảnh

| Model | Tham số (triệu) | helmet AP50 | no_helmet AP50 | **mAP50** | Δ so với YOLO26s | mAP50-95 | Train (phút) | Latency (ms) | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s | 10,0 | 0,8767 | 0,7897 | 0,8332 | mốc | 0,4132 | 48,4 | 16,8 | 29/30 |
| YOLO26s, freeze 5 | 10,0 | 0,8605 | 0,7658 | 0,8132 | −0,0200 | 0,3990 | 40,3 | 16,7 | 28/30 |
| YOLO26s, freeze 11 | 10,0 | 0,8748 | 0,7509 | 0,8129 | −0,0203 | 0,3962 | 35,3 | 16,7 | 29/30 |
| YOLO26l | 26,2 | 0,8707 | 0,8003 | **0,8355** | +0,0023 | 0,4161 | 125,1 | 48,5 | 29/30 |
| RT-DETR-L | 32,8 | 0,8530 | 0,7319 | 0,7924 | −0,0408 | 0,3917 | 182,2 | 68,5 | 23/30 |

Mốc này trong code và `runs.csv` ghi là "6000", nhưng thực tế là **5.822 ảnh**: toàn bộ ảnh train có nhãn helmet/no_helmet.

### 5.3 Thêm dữ liệu thì tăng bao nhiêu (mAP50)

| Model | 2.000 ảnh | 5.822 ảnh | Tăng thêm |
|---|---|---|---|
| YOLO26s | 0,7978 | 0,8332 | +0,0354 |
| YOLO26s, freeze 5 | 0,7957 | 0,8132 | +0,0175 |
| YOLO26s, freeze 11 | 0,7905 | 0,8129 | +0,0224 |
| YOLO26l | 0,8233 | 0,8355 | +0,0122 |
| RT-DETR-L | 0,7029 | 0,7924 | +0,0895 |

**Nhận xét**
- **RT-DETR-L kém YOLO26s** 0,095 ở 2.000 ảnh và 0,041 ở 5.822 ảnh. Nó hưởng lợi nhiều nhất khi thêm dữ liệu.
- **YOLO26l** hơn YOLO26s 0,026 ở 2.000 ảnh, nhưng gần như ngang ở 5.822 ảnh, trong khi chậm hơn gần 3 lần.
- **Freeze** không tăng mAP50. Ở 5.822 ảnh còn giảm khoảng 0,02. Lợi ích duy nhất là train nhanh hơn 16–27%.
- Chưa kết luận được "Transformer kém YOLO" nói chung, vì RF-DETR-S (B) chưa có số.

### 5.4 So với bản train đầy đủ

YOLO26s 2 lớp, cùng bộ chấm: 5.822 ảnh đạt **0,8332**, bản đầy đủ (12.566 ảnh + RFS) đạt **0,9080** (+0,0748).
Phần tăng này **không đến từ ảnh có nhãn nón mới**, vì mốc 5.822 đã dùng hết. Ba khả năng, chưa tách được:
1. Bản đầy đủ có thêm 6.744 ảnh không có nhãn nón, giúp model bớt báo nhầm trên loại ảnh này (chiếm khoảng một nửa tập test).
2. Bản đầy đủ có nhiều bước train hơn khoảng 2,5 lần.
3. Nhãn bị thiếu (mục 8): bản đầy đủ học theo cách gán nhãn của dataset nên có thể được lợi khi chấm.

## 6. Thí nghiệm C: YOLO26l, 12 lớp, toàn bộ dữ liệu

Câu hỏi: RF-DETR-S hơn YOLO26s do kiến trúc hay do to hơn? So với YOLO26l, model YOLO có cỡ gần RF-DETR-S.

| Model | Nguồn | Tham số (triệu) | mAP50 (12 lớp) | mAP50-95 | helmet AP50 | no_helmet AP50 | Latency (ms) | Train (phút) |
|---|---|---|---|---|---|---|---|---|
| YOLO26s | anh Dũng, Colab | 10,0 | 0,5665 | 0,3312 | 0,904 | 0,896 | 16,2 | 140,8 |
| **YOLO26l (C)** | Kaggle | 26,2 | **0,5764** | **0,3376** | 0,902 | 0,903 | 50,2 | 337,8 |
| RF-DETR-S | anh Dũng, Colab | 32,1 | 0,6315 | 0,3671 | 0,913 | 0,914 | 52,6 | ~400 (ước tính) |
| RT-DETR-L | anh Dũng, Colab | 32,8 | 0,5734 | 0,3288 | 0,900 | 0,882 | 44,7 | 394,8 |

Cùng tập test và pycocotools, nhưng khác môi trường (Kaggle torch 2.11, Colab torch 2.14.1), nên có thể lệch khoảng 0,01.

**AP50 từng lớp**

| Lớp | YOLO26s (anh Dũng) | **YOLO26l (C)** | RF-DETR-S (anh Dũng) |
|---|---|---|---|
| helmet | 0,904 | 0,902 | 0,913 |
| no_helmet | 0,896 | 0,903 | 0,914 |
| vest | 0,852 | 0,864 | 0,877 |
| no_vest | 0,352 | 0,396 | 0,536 |
| gloves | 0,664 | 0,663 | 0,720 |
| no_gloves | 0,365 | 0,318 | 0,452 |
| goggles | 0,029 | 0,108 | 0,384 |
| no_goggles | 0,277 | 0,289 | 0,288 |
| boots | 0,791 | 0,791 | 0,826 |
| no_boots | 0,000 | 0,000 | 0,000 |
| mask | 0,889 | 0,902 | 0,899 |
| no_mask | 0,780 | 0,781 | 0,769 |

- Tăng từ YOLO26s lên YOLO26l chỉ thêm 0,010 mAP50, còn kém RF-DETR-S 0,055. Vậy **số tham số không giải thích được lợi thế của RF-DETR-S**.
  Phần còn lại có thể do kiến trúc, trọng số pretrain DINOv2 hoặc cách train, chưa tách được.
- Lợi thế của RF-DETR-S nằm chủ yếu ở lớp khó như goggles, no_vest, no_gloves. **Riêng nón thì chênh chỉ khoảng 0,01.**
- `no_boots` gần 0 ở mọi model: do quá ít mẫu, không phải lỗi model.

## 7. Phần chưa có kết quả

### B: RF-DETR-S khi ít dữ liệu

| Train | helmet AP50 | no_helmet AP50 | mAP50 | Mốc so sánh: YOLO26s / YOLO26l |
|---|---|---|---|---|
| 2.000 ảnh | đang chạy | đang chạy | đang chạy | 0,7978 / 0,8233 |
| 5.822 ảnh | đang chạy | đang chạy | đang chạy | 0,8332 / 0,8355 |

### Kiểm lại bảng T4 của anh Đạt (YOLO26s, 12 lớp, Ultralytics)

| Run của anh Đạt | mAP50 test | mAP50-95 test | helmet AP50 | no_helmet AP50 | Bản chạy lại |
|---|---|---|---|---|---|
| v1fix (split bị rò rỉ), seed 0 | 0,7987 | 0,4967 | 0,9556 | 0,9241 | đang chạy |
| v1fix (split bị rò rỉ), seed 1 | 0,8015 | 0,4976 | 0,9550 | 0,9359 | đang chạy |
| v1.1 (split sạch), seed 0 | 0,5791 | 0,3357 | 0,8981 | 0,9076 | đang chạy |
| v1.1 (split sạch), seed 1 | 0,5818 | 0,3347 | 0,8985 | 0,9156 | đang chạy |

Ngưỡng đặt trước, theo độ lệch mAP50 test của từng run: ≤ 0,010 KHỚP; ≤ 0,030 LỆCH NHẸ; > 0,030 KHÔNG KHỚP.
Tham khảo: bản 12 lớp ở mục 3 (v1.1, seed 0) đạt mAP50 12 lớp 0,5885, lệch +0,0094 so với số của anh Đạt.

## 8. Hạn chế

- **1 seed mỗi cấu hình**, chưa có khoảng tin cậy.
- **Nhãn nón có thể bị thiếu nhiều.** "Nghi thiếu" là ảnh có nhãn mask/goggles (hoặc `no_`) nhưng không có nhãn nón, đếm tự động,
  chưa kiểm bằng mắt:

| Tập | Tổng ảnh | Có nhãn nón | Không có nhãn nón | Trong đó nghi thiếu nhãn |
|---|---|---|---|---|
| train | 12.566 | 5.822 | 6.744 | 4.148 (33%) |
| val | 3.590 | 1.855 | 1.735 | 898 (25%) |
| test | 1.795 | 901 | 894 | 520 (29%) |

  Nếu những ảnh này có nón hoặc đầu trần thật, model phát hiện đúng vẫn bị tính là báo nhầm, và AP của mọi model đều bị ảnh hưởng.
- So sánh YOLO với DETR là so **cả gói** (kiến trúc, pretrain, augmentation, learning rate), không chỉ kiến trúc.
- Chưa thử trên ảnh camera nhà máy.

## 9. Việc tiếp theo

1. Điền kết quả B và phần kiểm số anh Đạt khi chạy xong.
2. Seed 1 cho 2 lớp và 12 lớp (khoảng 4 giờ GPU).
3. YOLO26s với 5.822 ảnh nhưng số bước train bằng bản đầy đủ (khoảng 2 giờ GPU), để tách nguyên nhân ở mục 5.4.
4. Kiểm bằng mắt một mẫu ảnh test nghi thiếu nhãn nón.

## 10. Bằng chứng

Notebook đã chạy, **có đầy đủ output của Kaggle**, nằm trong `evidence/` (hướng dẫn: `evidence/README.md`).
Cả 16 dòng kết quả đều khớp giữa output trong notebook, `state.json` và `runs.csv`.

| Run | Notebook (`evidence/`) | Output trong notebook | Khớp runs.csv | Đường cong từng epoch | args.yaml |
|---|---|---|---|---|---|
| `2cls_s0` | `helmet-2cls-vs-12cls_output.ipynb` | khớp | có | 30 epoch | có |
| `12cls_s0` | `helmet-2cls-vs-12cls_output.ipynb` | khớp | có | 30 epoch | có |
| `2cls_musgd_s0` | `helmet-2cls-musgd_output.ipynb` | khớp | có | 30 epoch | có |
| `A_2000_yolo26s_f0` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_2000_yolo26s_f5` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_2000_yolo26s_f11` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_2000_rtdetr-l_f0` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_2000_yolo26l_f0` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_6000_yolo26s_f0` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_6000_yolo26s_f5` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_6000_yolo26s_f11` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_6000_rtdetr-l_f0` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_6000_yolo26l_f0` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | 30 epoch | có |
| `A_full_yolo26s_f0_2cls` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | chỉ chấm lại, không train | — |
| `A_full_yolo26s_f0_12cls` | `tvy-a-ultra-lowdata_output.ipynb` | khớp | có | chỉ chấm lại, không train | — |
| `C_full_yolo26l_f0_12cls` | `tvy-c-yolo26l-full_output.ipynb` | khớp | có | 30 epoch | có |

File `.log` của `helmet-2cls-vs-12cls` và `tvy-a-ultra-lowdata` bị Kaggle cắt mất phần đầu; với hai kernel này, dùng output trong notebook làm bằng chứng.

## 11. Nguồn số liệu

| Phần | File (trong `experiments/results/`) |
|---|---|
| Mục 3 | `helmet_2cls/state.json` |
| Mục 4 | `helmet_2cls_musgd/state.json` |
| Mục 5 | `tvy_a_ultra_lowdata/state.json`, `results/repro.json`, `runs/*/results.csv` |
| Mục 6 | `tvy_c_yolo26l_full/state.json`; số của anh Dũng: `PROGRESS.md` |
| Mục 7 | `ppe/benchmark/results/t4/yolo26s/state.json` trong repo anh Đạt |
| Mục 8 | `helmet_2cls/results/label_check.csv` |

Thư viện: ultralytics 8.4.249, torch 2.11.0+cu130 (Kaggle).
