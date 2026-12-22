# Báo cáo so sánh kết quả: phát hiện nón bảo hộ (helmet / no_helmet)

Cập nhật 22/12/2026. Dataset PPE-Unified v1.1, test 1.795 ảnh, GPU Tesla T4, **mỗi cấu hình 1 seed (seed 0)**.

## 1. Tóm tắt

| Câu hỏi | Kết quả chính | Kết luận |
|---|---|---|
| Vì sao chỉ giữ 2 lớp nón? | Nhà máy chỉ yêu cầu nón (hành vi #1, #5); 12 lớp lệch tới 425 lần | Cắt 10 lớp còn lại (mục 2) |
| Train 2 lớp có hơn 12 lớp không? | mAP50 nón 0,9058 so với 0,8999 (+0,0059) | Ngang nhau |
| MuSGD có hơn AdamW không? | 0,9017 so với 0,9058 (−0,0041) | Ngang nhau |
| A: ít dữ liệu, YOLO hay RT-DETR-L? | 2.000 ảnh: YOLO26s 0,7978, RT-DETR-L 0,7029. 5.822 ảnh: 0,8332 và 0,7924 | YOLO hơn ở cả hai mốc |
| A: freeze có giúp khi ít dữ liệu không? | Freeze 5 và 11 đều không cao hơn bản không freeze | Không |
| B: RF-DETR-S khi ít dữ liệu? | 2.000 ảnh: 0,8004 (YOLO26s 0,7978). 5.822 ảnh: 0,8119 (YOLO26s 0,8332) | Ngang ở 2.000 ảnh, kém YOLO26s ở 5.822 ảnh; yếu ở `no_helmet` |
| C: YOLO to hơn có đuổi kịp RF-DETR-S không? | mAP50 12 lớp: YOLO26l 0,5764, RF-DETR-S 0,6315 | Không |
| Số của anh Đạt có tái lập được không? | Chưa có | **Đang chạy** |

**Khuyến nghị tạm thời cho nhà máy:** dùng YOLO26s **2 lớp** (helmet, no_helmet), train trên toàn bộ dữ liệu. Bản này bắt nón
ngang bản 12 lớp mà bài toán gọn hơn và đúng nhu cầu. Kết quả B không cho lý do đổi sang RF-DETR-S. Chưa chốt cho tới khi thử trên
ảnh camera nhà máy.

## 2. Phân tích dữ liệu: vì sao chỉ giữ 2 lớp nón

Dataset PPE-Unified v1.1 có 12 lớp, gồm 6 cặp "có đeo / không đeo". Train 12.566 ảnh, val 3.590, test 1.795.

### 2.1 Số box của từng lớp

| Lớp | Box train | Tỉ lệ | Box train sau RFS | Box test | AP50 test (YOLO26l) | Nhà máy cần? |
|---|---|---|---|---|---|---|
| **`helmet`** | 11.058 | 30,9% | 12.268 | 1.974 | 0,902 | **Có** |
| **`no_helmet`** | 5.775 | 16,2% | 5.926 | 828 | 0,903 | **Có** |
| `no_gloves` | 4.547 | 12,7% | 4.842 | 407 | 0,318 | Không |
| `gloves` | 3.681 | 10,3% | 3.895 | 412 | 0,663 | Không |
| `no_goggles` | 2.867 | 8,0% | 3.403 | 267 | 0,289 | Không |
| `goggles` | 2.515 | 7,0% | 2.969 | 455 | 0,108 | Không |
| `vest` | 1.964 | 5,5% | 2.542 | 360 | 0,864 | Không |
| `no_mask` | 927 | 2,6% | 1.854 | 132 | 0,781 | Không |
| `mask` | 828 | 2,3% | 1.656 | 119 | 0,902 | Không |
| `boots` | 779 | 2,2% | 1.558 | 107 | 0,791 | Không |
| `no_vest` | 768 | 2,1% | 1.538 | 151 | 0,396 | Không |
| `no_boots` | 26 | 0,1% | 104 | 4 | 0,000 | Không |
| **Tổng** | **35.735** | 100% | **42.555** | **5.216** | | |

### 2.2 Dữ liệu lệch nặng giữa các lớp

- Lớp nhiều nhất (`helmet`, 11.058 box) gấp **425 lần** lớp ít nhất (`no_boots`, 26 box).
- Chỉ riêng 2 lớp nón đã chiếm **47,1%** số box train; 10 lớp còn lại chia nhau 52,9%.
- Nhân bản ảnh chứa lớp hiếm (RFS) chỉ giảm độ lệch xuống 118 lần, vẫn rất lệch.
- Lớp quá hiếm thì điểm đo không đáng tin: test chỉ có **4 box** `no_boots`, và AP50 của lớp này bằng 0.
- Ít dữ liệu **không phải nguyên nhân duy nhất** của điểm thấp: `goggles` có 2.515 box nhưng AP50 chỉ 0,108, còn `boots` có 779 box
  mà đạt 0,791. Độ khó của lớp hoặc chất lượng nhãn có thể cũng ảnh hưởng.

### 2.3 Nhà máy chỉ cần lớp nón

Trong 6 hành vi nhà máy yêu cầu (slide 4), chỉ có 2 hành vi liên quan đến PPE, và cả hai đều là **không đội nón bảo hộ**:

| Hành vi | Camera |
|---|---|
| #1 Nhân viên không đội nón bảo hộ | Outbound |
| #5 Nhân viên không đội nón bảo hộ | Dock nhập NVL |

Không hành vi nào cần áo phản quang, găng tay, kính, giày hay khẩu trang.

### 2.4 Quyết định: cắt 10 lớp, giữ `helmet` và `no_helmet`

| | 12 lớp | 2 lớp |
|---|---|---|
| Box train (trước RFS) | 35.735 | 16.833 |
| Lệch giữa lớp nhiều nhất và ít nhất | 425 lần | **1,9 lần** |
| Box test của lớp ít nhất | 4 | 828 |

- **Lý do chính là nhu cầu:** 10 lớp kia không phục vụ hành vi nào nhà máy yêu cầu. Dữ liệu lệch là lý do bổ sung.
- **Chỉ cắt nhãn, không bỏ ảnh.** Ở thí nghiệm 2 lớp so với 12 lớp (mục 4), hai bên train trên cùng một bộ ảnh.
- **Cắt lớp không làm model bắt nón tốt hơn rõ rệt:** 0,9058 so với 0,8999 mAP50, coi như ngang nhau. Lợi ích là bài toán gọn hơn,
  điểm mAP phản ánh đúng thứ nhà máy cần, và không mất độ chính xác ở lớp nón.
- Nếu sau này nhà máy cần thêm loại PPE khác, model 12 lớp vẫn dùng được, nhưng phải bổ sung dữ liệu cho các lớp hiếm.

## 3. Cách đọc số

- **Hai bộ chấm khác nhau, không trộn số giữa hai nhóm.** Mục 4 và 5 chấm bằng Ultralytics; mục 6, 7 và 8.1 chấm bằng pycocotools.
  Cùng một file trọng số vẫn ra số hơi khác:

| Trọng số | Ultralytics: helmet / no_helmet / mAP50 | pycocotools: helmet / no_helmet / mAP50 |
|---|---|---|
| YOLO26s 2 lớp | 0,9011 / 0,9104 / 0,9058 | 0,9123 / 0,9037 / 0,9080 |
| YOLO26s 12 lớp | 0,8957 / 0,9041 / 0,8999 | 0,9023 / 0,8921 / 0,8972 |

- **Chênh dưới khoảng 0,01 mAP50 coi như ngang nhau**, vì mới có 1 seed.
- mAP50 của bài 2 lớp (khoảng 0,9) và 12 lớp (khoảng 0,58) là hai thước đo khác nhau, không so trực tiếp.
- Latency ở mục 6, 7 và 8.1 gồm cả tiền và hậu xử lý; "suy luận" ở mục 4 và 5 chỉ tính phần model.

## 4. YOLO26s: 2 lớp so với 12 lớp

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

## 5. Optimizer: MuSGD so với AdamW (YOLO26s, 2 lớp)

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

## 6. Thí nghiệm A: ít dữ liệu, 2 lớp

30 epoch, ảnh 640, chấm trên toàn bộ 1.795 ảnh test bằng pycocotools.

### 6.1 Train 2.000 ảnh

| Model | Tham số (triệu) | helmet AP50 | no_helmet AP50 | **mAP50** | Δ so với YOLO26s | mAP50-95 | Train (phút) | Latency (ms) | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s | 10,0 | 0,8364 | 0,7592 | 0,7978 | mốc | 0,3893 | 20,0 | 16,9 | 27/30 |
| YOLO26s, freeze 5 | 10,0 | 0,8600 | 0,7314 | 0,7957 | −0,0021 | 0,3859 | 16,8 | 16,9 | 29/30 |
| YOLO26s, freeze 11 | 10,0 | 0,8508 | 0,7302 | 0,7905 | −0,0073 | 0,3831 | 15,0 | 16,7 | 30/30 |
| YOLO26l | 26,2 | 0,8502 | 0,7964 | **0,8233** | +0,0255 | 0,4098 | 49,5 | 48,2 | 29/30 |
| RT-DETR-L | 32,8 | 0,7947 | 0,6111 | 0,7029 | −0,0949 | 0,3399 | 70,5 | 67,2 | 29/30 |

### 6.2 Train 5.822 ảnh

| Model | Tham số (triệu) | helmet AP50 | no_helmet AP50 | **mAP50** | Δ so với YOLO26s | mAP50-95 | Train (phút) | Latency (ms) | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s | 10,0 | 0,8767 | 0,7897 | 0,8332 | mốc | 0,4132 | 48,4 | 16,8 | 29/30 |
| YOLO26s, freeze 5 | 10,0 | 0,8605 | 0,7658 | 0,8132 | −0,0200 | 0,3990 | 40,3 | 16,7 | 28/30 |
| YOLO26s, freeze 11 | 10,0 | 0,8748 | 0,7509 | 0,8129 | −0,0203 | 0,3962 | 35,3 | 16,7 | 29/30 |
| YOLO26l | 26,2 | 0,8707 | 0,8003 | **0,8355** | +0,0023 | 0,4161 | 125,1 | 48,5 | 29/30 |
| RT-DETR-L | 32,8 | 0,8530 | 0,7319 | 0,7924 | −0,0408 | 0,3917 | 182,2 | 68,5 | 23/30 |

Mốc này trong code và `runs.csv` ghi là "6000", nhưng thực tế là **5.822 ảnh**: toàn bộ ảnh train có nhãn helmet/no_helmet.

### 6.3 Thêm dữ liệu thì tăng bao nhiêu (mAP50)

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
- Đây là kết quả của RT-DETR-L, không phải của Transformer nói chung: RF-DETR-S cho kết quả khác (mục 8.1).

### 6.4 So với bản train đầy đủ

YOLO26s 2 lớp, cùng bộ chấm: 5.822 ảnh đạt **0,8332**, bản đầy đủ (12.566 ảnh + RFS) đạt **0,9080** (+0,0748).
Phần tăng này **không đến từ ảnh có nhãn nón mới**, vì mốc 5.822 đã dùng hết. Ba khả năng, chưa tách được:
1. Bản đầy đủ có thêm 6.744 ảnh không có nhãn nón, giúp model bớt báo nhầm trên loại ảnh này (chiếm khoảng một nửa tập test).
2. Bản đầy đủ có nhiều bước train hơn khoảng 2,5 lần.
3. Nhãn bị thiếu (mục 9): bản đầy đủ học theo cách gán nhãn của dataset nên có thể được lợi khi chấm.

## 7. Thí nghiệm C: YOLO26l, 12 lớp, toàn bộ dữ liệu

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

## 8. Thí nghiệm B và phần kiểm số anh Đạt

### 8.1 B: RF-DETR-S khi ít dữ liệu

Cùng ảnh train, cùng 1.795 ảnh test và cùng bộ chấm pycocotools với mục 6, nên so trực tiếp được. Batch 8 × tích luỹ 2, lr 1e-4, ảnh 640,
tối đa 30 epoch, dừng sớm khi 10 epoch liền không cải thiện.

| Train | Tham số (triệu) | helmet AP50 | no_helmet AP50 | **mAP50** | mAP50-95 | Train (phút) | Latency (ms) | Epoch tốt nhất |
|---|---|---|---|---|---|---|---|---|
| 2.000 ảnh | 32,0 | 0,8739 | 0,7269 | **0,8004** | 0,3925 | 53,7 | 49,6 | 14 (dừng ở 19) |
| 5.822 ảnh | 32,0 | 0,8972 | 0,7266 | **0,8119** | 0,4084 | 120,3 | 50,1 | 6 (dừng ở 16) |

**Chênh lệch: RF-DETR-S trừ model kia**

| So với | mAP50, 2.000 ảnh | mAP50, 5.822 ảnh | helmet AP50 (2.000 / 5.822) | no_helmet AP50 (2.000 / 5.822) |
|---|---|---|---|---|
| YOLO26s | +0,0026 | −0,0213 | +0,0375 / +0,0205 | −0,0323 / −0,0631 |
| YOLO26l | −0,0229 | −0,0236 | +0,0237 / +0,0265 | −0,0695 / −0,0737 |
| RT-DETR-L | +0,0975 | +0,0195 | +0,0792 / +0,0442 | +0,1158 / −0,0053 |

- **Ở 2.000 ảnh, RF-DETR-S ngang YOLO26s. Ở 5.822 ảnh, nó kém 0,021** và chậm hơn khoảng 3 lần.
- **RF-DETR-S bắt `helmet` tốt nhất nhưng bắt `no_helmet` kém YOLO26s và YOLO26l.** `no_helmet` chính là hành vi vi phạm nhà máy cần bắt,
  nên điểm yếu này quan trọng hơn con số mAP50 trung bình.
- Thêm dữ liệu từ 2.000 lên 5.822 ảnh chỉ tăng 0,0115 mAP50, và `no_helmet` không tăng (0,7269 và 0,7266). Chưa rõ nguyên nhân.
- **Hai model Transformer cho kết quả rất khác nhau** (RF-DETR-S hơn RT-DETR-L ở cả hai mốc), nên không thể nói chung "Transformer kém khi ít dữ liệu".
- Kết quả này **không nói lên RF-DETR-S 2 lớp trên toàn bộ dữ liệu**: cấu hình đó chưa chạy. Ở bản 12 lớp đầy đủ (mục 7), RF-DETR-S
  hơn YOLO26s khoảng 0,01–0,02 ở hai lớp nón.
- Khi chấm có bỏ 14.734 và 16.576 box mang `class_id` = 2, nằm ngoài hai lớp nón (id 0 và 1). Đây là ô thừa của đầu ra RF-DETR ở ngưỡng 0,001.

### 8.2 Kiểm lại bảng T4 của anh Đạt (YOLO26s, 12 lớp, Ultralytics)

| Run của anh Đạt | mAP50 test | mAP50-95 test | helmet AP50 | no_helmet AP50 | Bản chạy lại |
|---|---|---|---|---|---|
| v1fix (split bị rò rỉ), seed 0 | 0,7987 | 0,4967 | 0,9556 | 0,9241 | đang chạy |
| v1fix (split bị rò rỉ), seed 1 | 0,8015 | 0,4976 | 0,9550 | 0,9359 | đang chạy |
| v1.1 (split sạch), seed 0 | 0,5791 | 0,3357 | 0,8981 | 0,9076 | đang chạy |
| v1.1 (split sạch), seed 1 | 0,5818 | 0,3347 | 0,8985 | 0,9156 | đang chạy |

Ngưỡng đặt trước, theo độ lệch mAP50 test của từng run: ≤ 0,010 KHỚP; ≤ 0,030 LỆCH NHẸ; > 0,030 KHÔNG KHỚP.
Tham khảo: bản 12 lớp ở mục 4 (v1.1, seed 0) đạt mAP50 12 lớp 0,5885, lệch +0,0094 so với số của anh Đạt.

## 9. Hạn chế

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

## 10. Việc tiếp theo

1. Điền phần kiểm số anh Đạt khi chạy xong.
2. Seed 1 cho 2 lớp và 12 lớp (khoảng 4 giờ GPU).
3. YOLO26s với 5.822 ảnh nhưng số bước train bằng bản đầy đủ (khoảng 2 giờ GPU), để tách nguyên nhân ở mục 6.4.
4. Kiểm bằng mắt một mẫu ảnh test nghi thiếu nhãn nón.
5. (Tuỳ chọn) RF-DETR-S 2 lớp trên toàn bộ dữ liệu, để so với 0,9080 của YOLO26s.

## 11. Bằng chứng

Notebook đã chạy, **có đầy đủ output của Kaggle**, nằm trong `evidence/` (hướng dẫn: `evidence/README.md`).
16 dòng kết quả của mục 4–7 đều khớp giữa output trong notebook, `state.json` và `runs.csv`. Hai dòng của B hiện chỉ có output trong notebook,
chưa có `state.json` và `runs.csv` để đối chiếu.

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
| `B_2000_rfdetr-s_f0` | `tvy-b-rfdetr-lowdata_v4_output.ipynb` | có | chưa có file | chỉ trong log notebook | tham số trong code |
| `B_6000_rfdetr-s_f0` | `tvy-b-rfdetr-lowdata_v4_output.ipynb` | có | chưa có file | chỉ trong log notebook | tham số trong code |

File `.log` của `helmet-2cls-vs-12cls` và `tvy-a-ultra-lowdata` bị Kaggle cắt mất phần đầu; với hai kernel này, dùng output trong notebook làm bằng chứng.

## 12. Nguồn số liệu

| Phần | File (trong `experiments/results/`) |
|---|---|
| Mục 2 | Box từng lớp: `PROGRESS.md` (anh Dũng), 2 lớp nón khớp với `helmet_2cls/results/label_check.csv`; yêu cầu nhà máy: slide 4 `DDM501_AAP_Walkway_Compliance_v3` |
| Mục 4 | `helmet_2cls/state.json` |
| Mục 5 | `helmet_2cls_musgd/state.json` |
| Mục 6 | `tvy_a_ultra_lowdata/state.json`, `results/repro.json`, `runs/*/results.csv` |
| Mục 7 | `tvy_c_yolo26l_full/state.json`; số của anh Dũng: `PROGRESS.md` |
| Mục 8.1 | `evidence/tvy-b-rfdetr-lowdata_v4_output.ipynb`; số epoch suy ra từ log dừng sớm |
| Mục 8.2 | `ppe/benchmark/results/t4/yolo26s/state.json` trong repo anh Đạt |
| Mục 9 | `helmet_2cls/results/label_check.csv` |

Thư viện: ultralytics 8.4.249, rfdetr 1.13.2, torch 2.11.0+cu130 (Kaggle).
