# Phát hiện trộm điện từ dữ liệu tiêu thụ điện theo ngày SGCC (Electricity Theft Detection)

> **Đồ án môn Học máy (`CS114.R11`)** — Trường Đại học Công nghệ Thông tin, ĐHQG TP.HCM (UIT)  
> **Giảng viên hướng dẫn:** Cô Huỳnh Tân Bối

---

## 1. Thành viên & Phân công công việc

| Thành viên | MSSV | Phụ trách chính |
| :--- | :--- | :--- |
| **Nguyễn Toàn** | `24521795` | Khám phá dữ liệu (`1-eda.ipynb`), tiền xử lý – trích xuất đặc trưng – Ablation Study (`2-feature-engineering.ipynb`) và mô hình **LightGBM** |
| **Giảng Thế Anh** | `24520092` | Mô hình **Logistic Regression**, **Random Forest**, tổng hợp đánh giá, so sánh mô hình và phân tích lỗi (`3-modeling.ipynb`) |

---

## 2. Tổng quan bài toán & Dữ liệu (SGCC)

Bài toán đặt mục tiêu phân loại nhị phân phát hiện hộ tiêu thụ điện có hành vi gian lận (`FLAG = 1`) so với hộ bình thường (`FLAG = 0`) dựa trên chuỗi tiêu thụ điện năng hàng ngày (`kWh/ngày`) do Tập đoàn Lưới điện Quốc gia Trung Quốc (**SGCC**) công bố.

- **Quy mô dữ liệu gốc:** `42.372` khách hàng × `1.036` cột (`CONS_NO`, `FLAG` và `1.034` cột ngày từ `01/01/2014` đến `31/10/2016`, khuyết ngày lịch `18/09/2016`).
- **Làm sạch sơ cấp:** Loại bỏ `5` khách hàng thiếu dữ liệu `100%` toàn chuỗi, còn lại **`42.367` khách hàng**:
  - Bình thường (`FLAG = 0`): `38.755` hộ (`91,47%`)
  - Trộm điện (`FLAG = 1`): `3.612` hộ (`8,53%`) — mất cân bằng nhãn nghiêm trọng (`~10,7 : 1`).
- **Chia tập chống rò rỉ dữ liệu (Data Leakage):** Thực hiện **Stratified Split** theo khách hàng (`RANDOM_STATE = 42`, tỷ lệ `70% / 20% / 10%`) **ngay trước khi EDA** và cố định xuyên suốt toàn bộ quy trình:
  - **Train:** `29.656` khách hàng (`2.528` ca trộm — `8,52%`), chia sẵn **5-Fold Stratified Cross-Validation**.
  - **Validation:** `8.474` khách hàng (`723` ca trộm — `8,53%`) — dùng để chọn ngưỡng phân loại tối ưu `F2-score`.
  - **Test:** `4.237` khách hàng (`361` ca trộm — `8,52%`) — khóa kín, chỉ đánh giá một lần cuối cùng.

---

## 3. Quy trình tiền xử lý & Thiết kế đặc trưng

Toàn bộ bước tiền xử lý và trích xuất đặc trưng trong [`notebooks/2-feature-engineering.ipynb`](notebooks/2-feature-engineering.ipynb) được thiết kế **độc lập theo từng hộ khách hàng (row-wise)** nhằm loại bỏ tuyệt đối rò rỉ thông tin chéo giữa các tập dữ liệu, và được kiểm chứng bằng **Ablation Study** trên 5-Fold CV:

1. **Lọc cột ngày:** Loại bỏ duy nhất ngày lỗi hệ thống `03/10/2014` (thiếu `99,97%` trên tập Train), giữ lại **`1.033` ngày** để bảo toàn tín hiệu hành vi trộm điện giai đoạn Quý 4/2015.
2. **Xử lý ngoại lai:** Cắt trần mức tiêu thụ tại **`1.000 kWh/ngày`** (đồng thời lưu riêng đặc trưng đếm số ngày vượt ngưỡng gốc).
3. **Điền khuyết 2 tầng (Row-wise):**
   - **Tầng 1:** Nội suy tuyến tính (`np.interp`) cho các khe thiếu ngắn nằm ở giữa chuỗi có độ dài `<= 7` ngày (`3,37%` tổng số ô `NaN`).
   - **Tầng 2:** Điền trung vị cá nhân của chính hộ đó (`customer_median`) cho phần thiếu đầu/cuối chuỗi và các khe thiếu dài (`96,63%` tổng số ô `NaN`).
4. **Trích xuất đặc trưng:** Chọn **`102` đặc trưng** thuộc **Bộ B (`B_Base+HolidayEvent`)** (bao gồm phân phối tiêu thụ & ngày bằng `0`, xu hướng dài hạn & biến động ngày, cửa sổ trượt 7/30/90 ngày & mùa vụ, chất lượng dữ liệu gốc, dịp lễ lớn Tết/Quốc khánh & hành vi hòa mạng muộn, cùng các đặc trưng tương tác).

---

## 4. Kết quả thực nghiệm trên tập Test (`4.237` KH, `361` ca trộm)

Do dữ liệu mất cân bằng mạnh và chi phí bỏ sót ca trộm điện (`FN`) cao hơn chi phí kiểm tra nhầm (`FP`), đồ án chọn **`F2-score`** làm thang đo ưu tiên hàng đầu (đặt trọng số `Recall` cao gấp 4 lần `Precision`), kết hợp các thang đo bổ trợ `Precision`, `Recall`, `F1`, `AP (PR-AUC)` và `ROC-AUC`. Ngưỡng phân loại được tối ưu riêng trên tập `Validation` rồi áp cố định lên tập `Test`:

| Mô hình | Ngưỡng Val | F2 CV | **F2 Test** | Precision | Recall | F1 | AP (PR-AUC) | ROC-AUC | TP / FP / FN / TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(Baseline)* | `0,48` | `0,4534` | `0,4590` | `19,20%` | `70,36%` | `30,17%` | `0,3133` | `0,7821` | `254 / 1.069 / 107 / 2.807` |
| **Random Forest** *(Config 3)* | `0,24` | `0,4807` | `0,4842` | `26,37%` | `61,22%` | `36,86%` | `0,3771` | `0,8092` | `221 / 617 / 140 / 3.259` |
| **LightGBM** *(Config 0 — Chọn)* | `0,11` | `0,5259` | **`0,5331`** | **`32,26%`** | `63,71%` | **`42,83%`** | **`0,4726`** | **`0,8564`** | **`230 / 483 / 131 / 3.393`** |

**Nhận xét chính:**
- **LightGBM (Config 0)** vượt trội toàn diện trên cả 3 tập `CV / Val / Test` (`F2 Test = 0,5331`, `AP = 0,4726`, `ROC-AUC = 0,8564`), không có dấu hiệu overfitting khi hiệu năng trên `Test` nhất quán với `5-Fold CV`.
- So với Logistic Regression, LightGBM giảm hơn một nửa số ca báo động giả (`FP`: từ `1.069` xuống `483`) trong khi vẫn phát hiện được `230 / 361` ca trộm (`63,71%`) chỉ bằng việc thanh tra `713 / 4.237` hộ (`16,83%` tổng khách hàng).

---

## 5. Cấu trúc Repository

```text
.
├── README.md                              # Tài liệu tổng quan dự án
├── .gitignore                             # Quy tắc loại trừ dữ liệu nặng & tệp nội bộ
├── requirements.txt                       # Danh sách thư viện Python thực dùng
├── notebooks/
│   ├── 1-eda.ipynb                        # Bước 1: Kiểm toán, chia tập & EDA trên tập Train
│   ├── 2-feature-engineering.ipynb        # Bước 2: Tiền xử lý, Ablation Study & xuất 102 đặc trưng
│   └── 3-modeling.ipynb                   # Bước 3: Huấn luyện, so sánh 3 mô hình & phân tích lỗi
└── docs/
    ├── Energy Theft Detection.pdf         # Bộ slide thuyết trình cuối kỳ
    └── final_report_cs114.md              # Báo cáo kỹ thuật tổng hợp cuối kỳ
```

| Tệp / Thư mục | Mô tả |
| :--- | :--- |
| [`notebooks/1-eda.ipynb`](notebooks/1-eda.ipynb) | Kiểm toán bộ dữ liệu SGCC, lọc 5 hộ thiếu 100%, chia `Train/Val/Test` + `5-Fold CV` và phân tích EDA đầy đủ output. |
| [`notebooks/2-feature-engineering.ipynb`](notebooks/2-feature-engineering.ipynb) | Tiền xử lý 2 tầng row-wise, thực nghiệm Ablation (lọc cột ngày, mốc nội suy, bộ đặc trưng) và xuất 102 đặc trưng Bộ B. |
| [`notebooks/3-modeling.ipynb`](notebooks/3-modeling.ipynb) | Huấn luyện & tinh chỉnh `Logistic Regression`, `Random Forest`, `LightGBM`, tối ưu ngưỡng `Val`, đánh giá `Test` và phân tích lỗi. |
| [`docs/Energy Theft Detection.pdf`](docs/Energy%20Theft%20Detection.pdf) | Slide thuyết trình đồ án cuối kỳ môn `CS114.R11`. |
| [`docs/final_report_cs114.md`](docs/final_report_cs114.md) | Báo cáo chi tiết phương pháp luận, số liệu thực nghiệm và phân tích lỗi. |
| [`requirements.txt`](requirements.txt) | Danh sách các thư viện Python cần thiết để tái lập mã nguồn. |

---

## 6. Nền tảng thực thi & Hướng dẫn tái lập

Toàn bộ 3 notebook trong thư mục [`notebooks/`](notebooks/) đều giữ nguyên **100% mã nguồn và kết quả đầu ra** (bảng số liệu, biểu đồ, nhật ký chạy) để có thể xem trực tiếp trên GitHub.

### Liên kết thực thi trực tuyến theo thứ tự quy trình

| Thứ tự | Notebook | Nền tảng & Liên kết | Ghi chú đầu vào / đầu ra |
| :---: | :--- | :--- | :--- |
| **1** | [`1-eda.ipynb`](notebooks/1-eda.ipynb) | **Kaggle:** https://www.kaggle.com/code/ahihera/1-eda | Đọc dữ liệu gốc SGCC từ Kaggle ([`bensalem14/sgcc-dataset`](https://www.kaggle.com/datasets/bensalem14/sgcc-dataset)), xuất `splits.csv`. |
| **2** | [`2-feature-engineering.ipynb`](notebooks/2-feature-engineering.ipynb) | **Kaggle:** https://www.kaggle.com/code/ahihera/2-feature-engineering | Đọc dữ liệu SGCC gốc và `splits.csv` từ Notebook 1, chạy Ablation và xuất `data/processed/` (`features.csv`, `quality_features.csv`, `cleaned.csv`, `feature_info.csv`, `preprocessing.json`). |
| **3** | [`3-modeling.ipynb`](notebooks/3-modeling.ipynb) | **Google Colab** *(thực hiện bởi thành viên Giảng Thế Anh — đã lưu bản hoàn chỉnh kèm đầy đủ output trực tiếp tại [`notebooks/3-modeling.ipynb`](notebooks/3-modeling.ipynb))* | Đọc thư mục `data/processed/` xuất từ Notebook 2 để huấn luyện, chọn cấu hình qua 5-Fold CV, chọn ngưỡng trên `Val` và đánh giá trên `Test`. |

### Chạy lại trên máy cá nhân (tùy chọn)

Do tệp dữ liệu gốc SGCC (`~156 MB`) và các tệp trung gian (`cleaned.csv`, `features.csv`, mô hình `.joblib`) có dung lượng lớn nên không được lưu trữ trực tiếp trên GitHub. Để tái lập trên máy cá nhân:

1. Cài đặt thư viện cần thiết:
   ```bash
   pip install -r requirements.txt
   ```
2. Tải bộ dữ liệu SGCC (`data set.csv`) từ Kaggle (`bensalem14/sgcc-dataset`) và đặt vào `data/raw/data set.csv`.
3. Chạy tuần tự 3 notebook theo đúng thứ tự:
   `notebooks/1-eda.ipynb` → `notebooks/2-feature-engineering.ipynb` → `notebooks/3-modeling.ipynb` *(cập nhật lại đường dẫn thư mục đầu vào sang đường dẫn cục bộ nếu chạy ngoài Kaggle/Colab)*.
