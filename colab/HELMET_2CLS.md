# Hướng 2 lớp: chỉ train helmet / no_helmet

Đề xuất của Hoàng Hải và anh Đạt (21/12/2026): bỏ các lớp thừa, tập trung vào `helmet` và `no_helmet`.

## 1. Có nên làm không?

**Có, vì đúng nhu cầu nhà máy** (hành vi #1 và #5 chỉ hỏi về nón). Nhưng đừng kỳ vọng độ chính xác ở lớp nón tăng nhiều:

- Hải đã đo YOLO26s (nhánh `haimodel`, `haimodel/experiments/results/BAO_CAO_SO_SANH.md` mục 4): mAP50 cặp nón
  0,8999 (12 lớp) → 0,9058 (2 lớp), Δ +0,006, tức **ngang nhau** với 1 seed.
- mAP tăng từ khoảng 0,57 lên khoảng 0,90 khi bỏ lớp **không phải là model tốt lên**: phép trung bình đã bỏ các lớp khó
  (goggles, no_gloves, no_boots…). Chỉ được so AP của đúng 2 lớp nón giữa hai bên.

**Phần chưa ai đo:** RF-DETR-S 2 lớp trên **toàn bộ** dữ liệu. Hải mới chạy RF-DETR-S với 2.000 và 5.822 ảnh. (Nay đã đo, xem mục 5.)

## 2. Mốc so sánh (12 lớp, đã có; Colab T4, seed 0, pycocotools, test v1.1 1.795 ảnh)

| Run | helmet AP50 | no_helmet AP50 | Trung bình cặp |
|---|---|---|---|
| `h1_yolo26s_f0` | 0,9036 | 0,8956 | 0,8996 |
| `h2_rfdetr-s` | 0,9130 | 0,9138 | **0,9134** |
| `h2_rtdetr-l` | 0,9001 | 0,8820 | 0,8911 |

## 3. Thí nghiệm

| Run | Model | So với | Mục đích |
|---|---|---|---|
| `h3_yolo26s_2cls` | YOLO26s, 2 lớp | `h1_yolo26s_f0` | Lặp lại độc lập kết quả của Hải trên cùng môi trường với bảng 12 lớp |
| `h3_rfdetr-s_2cls` | RF-DETR-S, 2 lớp | `h2_rfdetr-s` | Câu hỏi mới |

Chỉ **nhãn** thay đổi. Ảnh train (12.566 + 1.923 bản sao RFS tính theo 12 lớp), siêu tham số, seed 0, thư viện và bộ chấm giữ
nguyên. Box của 10 lớp kia bị bỏ; ảnh vẫn giữ làm nền.

**Luật kết luận, đặt trước khi có kết quả** (Δ = 2 lớp − 12 lớp, AP50 trung bình cặp nón):

| Δ | Kết luận |
|---|---|
| ≥ +0,02 | 2 lớp tốt hơn |
| trong ±0,01 | ngang nhau: chọn 2 lớp vì gọn hơn và đúng nhu cầu |
| ≤ −0,02 | 12 lớp tốt hơn |
| còn lại | chưa rõ: cần thêm seed |

**Hạn chế:** 1 seed; nhiều ảnh nghi thiếu nhãn nón (theo Hải: 520 / 1.795 ảnh test); chưa thử trên ảnh camera nhà máy.

## 4. Lệnh (Docker + Colab)

```powershell
python colab/make_colab_notebook.py --tag h3_rfdetr-s_2cls --model rfdetr-s --classes helmet no_helmet
docker exec aap-colab bash run_until_done.sh notebooks/h3_rfdetr-s_2cls.ipynb
```

`compare_with_t4.py` tự bỏ qua các run có `--classes`, để mAP 2 lớp không lẫn vào bảng 12 lớp.

## 5. Kết quả

### YOLO26s (xong 25/12/2026): ngang nhau

AP50 trên test, pycocotools:

| Run | helmet | no_helmet | Trung bình cặp |
|---|---|---|---|
| `h1_yolo26s_f0` (12 lớp) | 0,9036 | 0,8956 | 0,8996 |
| `h3_yolo26s_2cls` (2 lớp) | 0,9096 | 0,8848 | 0,8972 |
| Δ | +0,0060 | −0,0108 | **−0,0024** |

- Δ nằm trong ±0,01, nên theo luật ở mục 3 là **ngang nhau**. Khớp với kết quả của Hải (+0,006, bộ chấm Ultralytics).
- Theo từng lớp: `helmet` nhích lên, `no_helmet` (lớp dùng để cảnh báo) giảm nhẹ. Mới 1 seed, chưa đủ để coi là khác biệt thật.
- Tốc độ và kích thước gần như không đổi: 15,64 so với 16,19 ms/ảnh (batch 1, T4); 9,95 so với 9,96 triệu tham số.
- Kiểm tra: 30/30 epoch, 0 lỗi; sau khi lọc, test còn 2.802 box nón trong 901 / 1.795 ảnh, số ảnh còn lại là nền.

### RF-DETR-S (xong 25/12/2026): ngang nhau

| Run | helmet | no_helmet | Trung bình cặp |
|---|---|---|---|
| `h2_rfdetr-s` (12 lớp) | 0,9130 | 0,9138 | 0,9134 |
| `h3_rfdetr-s_2cls` (2 lớp) | 0,9120 | 0,9076 | 0,9098 |
| Δ | −0,0010 | −0,0062 | **−0,0036** |

- Δ nằm trong ±0,01, nên theo luật ở mục 3 là **ngang nhau**, giống YOLO26s.
- Dừng sớm sau epoch 15 (patience 10), tốt nhất ở epoch 5. Chạy qua 2 phiên Colab, resume từ epoch 5. 0 lỗi.
- Latency 40,8 ms/ảnh (bản 12 lớp: 52,6), đo trên hai VM Colab khác nhau, nên chưa kết luận là nhanh hơn.

### Khoảng tin cậy (bootstrap ghép cặp 1.000 lần theo ảnh test)

`python colab/helmet_2cls_ci.py` → `results/compare/helmet_2cls_ci.json`. AP tự tính khớp pycocotools ở cả 4 run.

| So sánh | Δ trung bình cặp [CI 95%] | Δ `no_helmet` [CI 95%] |
|---|---|---|
| YOLO26s: 2 lớp − 12 lớp | −0,002 [−0,015; +0,009] | −0,011 [−0,034; +0,009] |
| RF-DETR-S: 2 lớp − 12 lớp | −0,004 [−0,012; +0,004] | −0,006 [−0,019; +0,004] |
| 2 lớp: RF-DETR-S − YOLO26s | **+0,013 [+0,001; +0,027]** | **+0,023 [+0,000; +0,047]** |
| 12 lớp: RF-DETR-S − YOLO26s | **+0,014 [+0,005; +0,024]** | **+0,018 [+0,005; +0,032]** |

CI này chỉ đo độ bất định của tập test, không đo độ bất định do seed.

### Mức ảnh: phát hiện ảnh có người không đội nón

(188 / 1.795 ảnh test; tính 26/12; ngưỡng chọn trên val; bootstrap 1.000 lần, giữ nguyên ngưỡng)

| So sánh [CI 95%] | Accuracy | Recall | F1 | AUC-ROC |
|---|---|---|---|---|
| YOLO26s: 2 lớp − 12 lớp | −0,006 [−0,012; −0,001] | −0,043 [−0,082; −0,006] | −0,026 [−0,050; −0,005] | −0,014 [−0,025; −0,005] |
| RF-DETR-S: 2 lớp − 12 lớp | −0,002 [−0,009; +0,004] | +0,000 [−0,034; +0,037] | −0,006 [−0,028; +0,016] | +0,006 [+0,003; +0,010] |
| 2 lớp: RF-DETR-S − YOLO26s | +0,006 [−0,002; +0,013] | +0,064 [+0,024; +0,111] | +0,030 [+0,002; +0,056] | +0,025 [+0,014; +0,038] |

- **YOLO26s 2 lớp kém bản 12 lớp một chút** ở Accuracy, Recall, F1 và AUC-ROC, CI không chứa 0. Cụ thể: bỏ sót 27 ảnh vi phạm thay vì 19.
- **RF-DETR-S:** Accuracy, Recall, F1 không phân biệt được; AUC-ROC của bản 2 lớp cao hơn rất ít.
- **Đây là chỉ số phụ, tính sau khi đã có kết quả AP50**, xem nhiều chỉ số cùng lúc và chỉ có 1 seed. Kết luận chính vẫn theo luật AP50 đặt trước (ngang nhau). Muốn chắc YOLO26s 2 lớp có kém thật không thì phải chạy thêm seed.

| Model | Số lớp train | mAP@50 (2 lớp nón) | Accuracy | Precision | Recall | F1 | AUC-ROC | Log loss | Ảnh vi phạm: đúng / bỏ sót | Báo nhầm |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO26s (#2) | 12 | 0,8996 | 0,9226 | 0,5848 | 0,8989 | 0,7086 | 0,9695 | 0,1603 | 169 / 19 | 120 |
| **YOLO26s 2 lớp** | 2 | 0,8972 | 0,9164 | 0,5669 | 0,8564 | 0,6822 | 0,9555 | 0,1890 | 161 / 27 | 123 |
| RF-DETR-S (#6) | 12 | 0,9134 | 0,9242 | 0,5884 | 0,9202 | 0,7178 | 0,9737 | 0,1707 | 173 / 15 | 121 |
| **RF-DETR-S 2 lớp** | 2 | 0,9098 | 0,9220 | 0,5805 | 0,9202 | 0,7119 | 0,9801 | 0,1570 | 173 / 15 | 125 |

### Kết luận chung

- **Bỏ 10 lớp thừa không làm model bắt nón tốt hơn**, đúng ở cả hai kiến trúc. Lý do chọn 2 lớp là gọn và đúng nhu cầu, không phải chính xác hơn.
- **RF-DETR-S hơn YOLO26s một chút ở lớp nón** (khoảng +0,013; bản 2 lớp chỉ vừa qua mức có ý nghĩa), nhưng chậm hơn khoảng 2,6–3,3 lần.
- **Trên thiết bị biên:** YOLO26s; ưu tiên không bỏ sót thì giữ bản 12 lớp và chỉ dùng đầu ra nón (tốc độ như nhau). **Có GPU và ưu tiên bắt `no_helmet`:** RF-DETR-S.

### Ghi chú

Smoke test (`smoke_2cls_rfdetr-s`, 2 epoch, 10% ảnh đầu theo tên file, chỉ gồm nguồn dễ) chạy hết pipeline; **AP 0,98 của nó không dùng được**.

Lưu ý: `data_counts` trong `state.json` là số box của dataset gốc 12 lớp, đếm trước khi lọc lớp.
