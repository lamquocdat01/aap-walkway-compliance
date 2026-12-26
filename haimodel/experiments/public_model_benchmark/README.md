# Benchmark model PPE công khai trên Roboflow (không train lại)

Người làm: Bùi Thịnh. Ngày chạy: 15/12/2026. Dataset PPE-Unified v1.1, **test 1.795 ảnh**, chấm bằng pycocotools (mAP@50).

Câu hỏi: model PPE công khai trên Roboflow Universe có dùng được thẳng trên ảnh của nhóm không, so với model nhóm tự train?

## Tóm tắt dễ hiểu

- **Làm gì:** lấy 3 model phát hiện đồ bảo hộ có sẵn trên Roboflow (người khác train, mình **không train lại**), cho thi trên 1.795 ảnh test của nhóm, rồi so điểm với model nhóm tự train (RF-DETR).
- **Điểm mAP50** nằm từ 0 đến 1, càng cao càng tốt. Model vẽ khung quanh vật (ví dụ cái nón); khung trùng khung người gán nhãn khoảng một nửa trở lên thì tính là đúng.
- **Kết quả:** cả 3 model công khai kém model nhóm 2 đến 3,5 lần. Riêng lớp nón (`helmet`), model nhóm đạt 0,915, model công khai chỉ 0,35 đến 0,51. Lớp `no_helmet` (không đội nón), lớp nhà máy cần để phát hiện vi phạm, model công khai gần như không bắt được (0,009 và 0,247).
- **Vì sao điểm trên trang Roboflow cao (74 đến 85%) mà ở đây thấp:** họ đo trên ảnh cùng nguồn với ảnh họ train; ảnh của nhóm đến từ nguồn khác nên model không tổng quát được. Đây là suy đoán hợp lý, chưa kiểm chứng riêng.
- **Có công bằng không:** hai bên chấm bằng cùng một đoạn code, chỉ so trên những lớp cả hai có, và có chấm thêm một lượt đã bỏ các ảnh test gần trùng với ảnh train của họ (điểm của họ còn thấp hơn, nên không phải do ảnh lệch).
- **Kết luận:** không nên dùng thẳng model công khai cho nhà máy; việc gộp 3 bộ dữ liệu và train model riêng là có cơ sở.

## Giải thích chi tiết, từng bước

### Bối cảnh: lead muốn biết điều gì?
Nhóm đã gộp 3 bộ ảnh trên Roboflow thành một bộ chung (PPE-Unified, 17.951 ảnh, 12 loại đồ bảo hộ) rồi train model riêng. Câu hỏi của lead: *model nhóm tự train có thật sự tốt không, hay các model có sẵn trên mạng còn tốt hơn?* Để trả lời phải so sánh với "thị trường", theo hai hướng:

| Hướng | Làm gì | Trả lời câu hỏi nào |
|---|---|---|
| **A: đổi loại model, dạy trên ảnh của nhóm** | Thử YOLO11s và RF-DETR Small, so với YOLO26s và RT-DETR-L có sẵn | Nếu đổi sang loại model khác thì có tốt hơn không? |
| **B: lấy model người khác, không dạy lại** | Lấy 3 model công khai trên Roboflow, cho thi trên ảnh của nhóm | Dùng thẳng đồ có sẵn thì có đủ tốt không? |

### Hướng A: đổi loại model (kết quả ngắn)
Train các loại model khác nhau trên **cùng ảnh, cùng đề thi** (1.795 ảnh test). Điểm mAP50 lần lượt: YOLO26s 0,580; RT-DETR-L 0,580; YOLO11s 0,578; RF-DETR Small 0,616.
Hiểu đơn giản: **4 loại model cho điểm gần như bằng nhau**, chỉ RF-DETR nhỉnh hơn khoảng 0,036 và mới chạy 1 lần nên chưa chắc. Bài học: đổi loại model không giải quyết được vấn đề; cái quyết định là dữ liệu.

### Hướng B: lấy model có sẵn (phần chính của PR này)
1. **Chọn model.** Chọn 3 model PPE công khai (dhnoi, 42krk, dtt2i), đều dùng được thương mại (giấy phép CC BY 4.0).
2. **Không dạy lại.** Giống như thuê một thợ đã học nghề ở nơi khác về làm thử ngay, không huấn luyện thêm.
3. **Cho thi cùng một đề.** 1.795 ảnh test của nhóm, mà model chưa từng thấy.
4. **Chấm cùng một thước.** Dùng một đoạn code chấm cho cả model công khai lẫn model nhóm, để không bên nào được "chấm dễ" hơn. Mình tự kiểm tra thước chấm này: chấm model nhóm ra 0,615, khớp 0,616 của công cụ chính thức.
5. **Chỉ so những lớp cả hai cùng có.** Ví dụ model 42krk chỉ có 4 lớp (nón, áo, găng, giày) nên chỉ so 3 lớp, bỏ giày vì "giày" của họ không phải ủng bảo hộ.
6. **Kiểm tra có bị "thiên vị" không.** Có thể ảnh test của nhóm giống ảnh họ đã dùng để train, khiến họ được lợi. Mình tải ảnh train của họ về, tìm các ảnh test gần giống, rồi chấm thêm một lượt đã bỏ các ảnh đó. Kết quả: điểm của họ **còn thấp hơn**, nghĩa là điểm thấp không phải do thiếu công bằng.

### Cách đọc bảng kết quả
- Mỗi con số là **mAP50**, từ 0 đến 1. Ví dụ 0,915 nghĩa là model tìm đúng cái nón ở khoảng 91 trên 100 lần. 0,35 nghĩa là chỉ khoảng 35 trên 100 lần.
- Cột "RF-DETR nhóm" luôn cao hơn cột "Model công khai" trên cùng một dòng, tức là model nhóm thắng ở mọi so sánh.
- **Đừng so điểm giữa các model công khai với nhau**, vì mỗi model được tính trên số lớp khác nhau (3, 6, 8 lớp). Chỉ so từng model với RF-DETR trên cùng bộ lớp.

### Vì sao quan trọng với nhà máy
Nhà máy cần phát hiện người **không đội nón** (lớp `no_helmet`). Model công khai gần như không làm được việc này trên ảnh của nhóm (0,009 với dhnoi, 0,247 với dtt2i; 42krk không có lớp này), còn model nhóm đạt 0,913. Nếu dùng thẳng đồ có sẵn thì hệ thống sẽ bỏ sót hầu hết người không đội nón.

### Những gì chưa chắc (nói thẳng)
- Mỗi model chỉ chạy 1 lần, RF-DETR của nhóm chỉ 1 seed (seed 0), nên con số có thể dao động chút.
- Lý do điểm trên trang Roboflow cao (74 đến 85%) mà ở đây thấp mới là suy đoán hợp lý (họ đo trên ảnh cùng nguồn với ảnh họ train), chưa kiểm chứng riêng.
- Chưa thử trên ảnh camera nhà máy thật.

## 1. Cách làm

- Ba model công khai, **không train lại, không finetune**, chạy nguyên xi qua thư viện `inference` với confidence 0,001:

| Model | Mã model | Kiến trúc ghi trên trang | Lớp |
|---|---|---|---|
| dhnoi | `ppe-detection-dhnoi/12` | YOLOv12 | 10 lớp (helmet, vest, glasses, gloves, shoes và các lớp `no-`) |
| 42krk | `ppe-detection-yolov11-42krk/1` | Roboflow 3.0 Object Detection (Fast) | 4 lớp: helmet, vest, gloves, shoes |
| dtt2i | `personal-protective-equipment-dtt2i` (bản mới nhất) | không ghi | 6 lớp: helmet, no-helmet, vest, no-vest, gloves, no-gloves |

  Giấy phép của ba bộ dữ liệu: CC BY 4.0. Điểm mAP trên trang Roboflow của họ (74,2% và 85,1% cho dhnoi, 42krk) là trên tập test của họ, không phải của nhóm.
- Model nhóm để so: **RF-DETR Small**, 12 lớp, 1 seed (seed 0), finetune trên PPE-Unified v1.1. **Cùng đoạn code chấm** cho cả hai bên, và chỉ so trên những lớp mà model công khai có.
- Ghép tên lớp: glasses → goggles, các lớp `no-xxx` → `no_xxx`. **Bỏ `boots` / `no_boots`**, vì "shoes" của họ là giày thường chứ không phải ủng bảo hộ.
- Kiểm trùng dữ liệu: tải bộ ảnh train của từng model, so dHash với 1.795 ảnh test (khoảng cách ≤ 6 bit coi là gần trùng), rồi chấm thêm một lượt đã bỏ ảnh trùng.
- Kiểm tra bộ chấm: RF-DETR 12 lớp chấm bằng code này ra mAP50 0,6151 và mAP50-95 0,3553, khớp 0,6157 / 0,3556 của công cụ chấm chính thức của `rfdetr`.

## 2. Kết quả

**mAP50 trung bình trên các lớp so được** (mỗi model so trên số lớp khác nhau, nên **không so điểm giữa các model công khai với nhau**, chỉ so từng model với RF-DETR trên cùng bộ lớp):

| Model công khai | Số lớp so | Phạm vi | Số ảnh | Model công khai | RF-DETR nhóm |
|---|---|---|---|---|---|
| dhnoi | 8 | cả tập test | 1.795 | 0,1686 | 0,6023 |
| dhnoi | 8 | bỏ ảnh trùng | 1.694 | 0,1546 | 0,5962 |
| 42krk | 3 | cả tập test | 1.795 | 0,4213 | 0,8415 |
| 42krk | 3 | bỏ ảnh trùng | 1.603 | 0,3595 | 0,8428 |
| dtt2i | 6 | cả tập test | 1.795 | 0,3391 | 0,7254 |
| dtt2i | 6 | bỏ ảnh trùng | 1.463 | 0,2745 | 0,6643 |

**Riêng hai lớp nón** (lớp nhà máy cần, xem `BAO_CAO_SO_SANH.md` mục 2.3), AP50 trên cả tập test:

| Lớp | dhnoi | 42krk | dtt2i | RF-DETR nhóm |
|---|---|---|---|---|
| helmet | 0,4344 | 0,5119 | 0,3470 | 0,9151 |
| no_helmet | 0,0090 | không có lớp này | 0,2467 | 0,9125 |

## 3. Nhận xét

- Cả ba model công khai **kém model nhóm rất nhiều**, kể cả ở lớp nón: `helmet` chỉ 0,35 đến 0,51 so với 0,915. `no_helmet`, lớp quyết định hành vi vi phạm, gần như không bắt được (0,009) hoặc yếu (0,247).
- **Bỏ ảnh gần trùng thì điểm model công khai còn thấp hơn** (ví dụ dtt2i 0,339 xuống 0,275). Vậy điểm thấp không phải do ảnh test khác lạ so với dữ liệu họ đã thấy, mà do model không tổng quát sang ảnh của nhóm.
- Gợi ý nguyên nhân (chưa kiểm chứng): khác nguồn ảnh, khác cách gán nhãn (ví dụ `no-helmet` định nghĩa khác), và điểm cao trên trang Roboflow đo trên tập test cùng phân phối với tập train của họ.
- Kết luận cho báo cáo: **không nên dùng thẳng model công khai cho nhà máy**; việc gộp 3 bộ dữ liệu và train model riêng là có cơ sở.

## 4. Hạn chế

- Mỗi model chạy 1 lần. RF-DETR của nhóm chỉ 1 seed. Điểm tính trên cả tập test ở confidence 0,001, chưa chọn ngưỡng vận hành.
- Số lớp so khác nhau giữa các model; một phần chênh lệch có thể đến từ việc lớp nào được tính.
- "Gần trùng" đo bằng dHash, chưa kiểm bằng mắt. Cả ba bộ ảnh train đều tải được lần chạy này; nếu sau này một bộ không tải được thì dòng "bỏ ảnh trùng" của model đó sẽ vắng.
- Số RF-DETR ở đây (12 lớp 0,6151) lệch nhẹ so với RF-DETR-S của anh Dũng (0,6315, Colab) vì khác lần train và môi trường; cùng chiều hướng.
- Model công khai có thể được cập nhật phiên bản trên Roboflow, nên chạy lại sau này có thể ra số khác.

## 5. Chạy lại

`public_models_vs_ours.ipynb` chạy trên Kaggle (GPU T4, Internet On). Cần: dataset `quocdatlam/ppe-unified-v1fix-v11`, checkpoint RF-DETR (`checkpoint_best_total.pth`) làm input, và **secret `ROBOFLOW_API_KEY`** trong Kaggle Secrets. Notebook đọc key từ Secrets, không lưu key trong file. Chạy khoảng 28 phút.

## 6. Kết quả phụ: các kiến trúc khác trên v1.1, 12 lớp

mAP50 test (Ultralytics, trừ RF-DETR chấm bằng công cụ COCO): YOLO26s 0,580 (2 seed), RT-DETR-L 0,580, YOLO11s 0,578 (1 seed), RF-DETR Small 0,616 (1 seed). Bốn kiến trúc nằm sát nhau, chỉ RF-DETR nhỉnh hơn.
