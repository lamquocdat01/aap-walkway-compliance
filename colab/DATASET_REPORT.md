# PPE-Unified v1.1: kiểm tra dataset trước khi train

Số liệu đếm lại ngày 19/12/2026 từ bản Kaggle `quocdatlam/ppe-unified-v1fix-v11`, bằng các script:
- `colab/dataset_stats.py`: đếm từ manifest và label;
- `colab/check_fixes.py`: kiểm tra các bản sửa nhãn.

Tài liệu gốc: `README.md`, `ERRATA.md`, `v1.1/DATASET_CARD.md` của dataset.

## 1. Tình trạng xử lý

| Bước | Trạng thái | Bằng chứng |
|---|---|---|
| Gộp 3 nguồn Roboflow (A, B, C) về 12 lớp (6 cặp tuân thủ/vi phạm) | ✅ | `data.yaml`: nc 12 |
| Letterbox 640×640 | ✅ | dataset card |
| Khử trùng lặp theo ID nguồn và MD5 | ✅ | 17.951 `source_image_id` duy nhất |
| Sửa 6 lỗi nhãn (`FIXES.csv`: clip 4 box tràn biên, bỏ 2 box mâu thuẫn) | ✅ đã áp dụng | `check_fixes.py`: 6/6 applied; tổng 51.177 box, khớp README |
| Chia lại theo nhóm near-duplicate (v1.1) | ✅ | 1.770 nhóm, 0 nhóm nằm ở hai split |
| Validator 8 điểm | ✅ 8/8 (v1.1); 7/8 (v1fix, rớt điểm leakage) | dataset card |

Lưu ý: cột `n_boxes` trong `manifest.csv` vẫn còn đếm 2 box đã bị xoá (tổng 51.179). **Label mới là nguồn chuẩn (51.177).**

## 2. Quy mô

| | Ảnh | Box | Ảnh nền (không có box) |
|---|---|---|---|
| Train | 12.566 (70,0%) | 35.735 | 409 |
| Val | 3.590 (20,0%) | 10.226 | 119 |
| **Test** | **1.795 (10,0%)** | **5.216** | 59 |
| **Tổng** | **17.951** | **51.177** | 587 |

## 3. Mất cân bằng lớp (box, v1.1)

| Lớp | Train | Val | Test | | Lớp | Train | Val | Test |
|---|---|---|---|---|---|---|---|---|
| helmet | 11.058 | 3.449 | 1.974 | | no_helmet | 5.775 | 1.675 | 828 |
| vest | 1.964 | 580 | 360 | | no_vest | 768 | 204 | 151 |
| gloves | 3.681 | 927 | 412 | | no_gloves | 4.547 | 1.208 | 407 |
| goggles | 2.515 | 716 | 455 | | no_goggles | 2.867 | 734 | 267 |
| boots | 779 | 223 | 107 | | **no_boots** | **26** | **7** | **4** |
| mask | 828 | 238 | 119 | | no_mask | 927 | 265 | 132 |

- Lớp nhiều nhất so với lớp ít nhất trong train: helmet/no_boots ≈ **425 : 1**. Bỏ no_boots ra thì tỉ lệ này là helmet/boots ≈ 14 : 1.
- **no_boots chỉ có 4 box trong test**, nên AP của lớp này không đáng tin. Báo cáo riêng và loại khỏi các so sánh theo lớp (`rfdetr_vs_yolo_eval.py --min-gt 10`).

**Đã xử lý (trong mọi notebook):**
- **Repeat-factor sampling** chỉ trên train (t = 0,15, cap 4): nhân bản ảnh chứa lớp hiếm, thêm **+1.923 ảnh** (log Colab).
- Val và test **không** bị đụng: `yolo2coco.split_files` từ chối file `_rfs` ngoài train.
- Chia split có phân tầng theo lớp (iterative stratification), nên mọi lớp đều có mặt ở cả 3 split.

**Chưa làm:** class-weighted loss hoặc focal loss riêng, thu thập thêm dữ liệu cho no_boots/no_vest.

## 4. Distribution shift

**(a) Giữa các split (do chia theo nhóm).** Nhóm lớn nhất có 1.910 ảnh phải đi nguyên khối, nên tỉ lệ nguồn bị lệch:

| Nguồn | Train | Val | Test |
|---|---|---|---|
| A (công trường, mũ bảo hộ) | 21,6% | **31,2%** | 19,1% |
| B (ảnh khó, vest/boots) | 13,2% | 18,7% | **18,9%** |
| C (nhà máy, cận cảnh) | 65,2% | 50,1% | 62,1% |

Lệch tỉ lệ box theo lớp lớn nhất là **4,12 điểm %** (v1: 0,07). Test có nhiều ảnh nguồn B (khó) hơn train, nên mAP test v1.1 thấp hơn mAP val là có lý do.

**Cách xử lý:** chấp nhận độ lệch này để đổi lấy test không rò rỉ. Mọi model được so trên **cùng một** tập test, nên so sánh vẫn công bằng. Nên báo cáo thêm AP theo từng nguồn (cột `source` trong manifest).

**(b) Ngoài miền (domain shift tới camera thật).** E3 (SH17) cho thấy mAP giảm 70–88 điểm. PPE_04 trên SH17: 0,172.

**Cách xử lý:** chưa có. Cần fine-tune trên ảnh camera nhà máy; đây là giới hạn cần ghi rõ trong báo cáo.

## 5. Chống rò rỉ dữ liệu vào test

| Lớp bảo vệ | Cách làm | Kiểm chứng |
|---|---|---|
| 1. Dữ liệu | Chia theo nhóm liên thông của ba loại cạnh: tier 1 (cùng ID hoặc MD5), tier 2a (DINOv2 cos ≥ 0,98 hoặc pHash = 0), tier 2b (frame video lệch ≤ 2) | 0 nhóm và 0 `source_image_id` nằm ở hai split (`dataset_stats.py`); 0 cặp 2a/2b xuyên split ở θ 0,98 |
| 2. Augmentation | RFS và augmentation chỉ áp lên train, sau khi đã chia split (khác Roboflow, vốn augment trước khi chia) | assert trong `yolo2coco.split_files` |
| 3. Chọn model | Early stopping, `best.pt` và mọi HP đều chọn trên **val** | `train()` của Ultralytics/RF-DETR chỉ đọc val |
| 4. Test | Chạy **đúng một lần** mỗi run, sau khi đã chốt checkpoint; không dùng để chọn gì | notebook: một lần `val(split="test")` và một lần predict test |
| 5. Đúng dataset | Notebook kiểm tra số ảnh/box từng split; v1fix test phải là 1.795/5.114 | cell CHECK |
| 6. Tách biệt với v1fix | v1fix chỉ dùng để đo mức thổi phồng, **không** dùng làm kết quả chính | `README.md` của dataset |

**Rủi ro còn lại (cần ghi trong báo cáo):**
- Dưới ngưỡng vận hành vẫn còn cặp gần giống xuyên split: 2.218 cặp ở cos 0,95 và 14.078 cặp ở 0,90 (audit top-5). Vì vậy v1.1 "sạch ở mức copy và frame liền kề", **không** phải sạch tuyệt đối về cảnh.
- Backbone pretrained (COCO, DINOv2) có thể đã thấy ảnh web giống các nguồn Roboflow. Rủi ro này không kiểm soát được, áp dụng như nhau cho mọi model.
