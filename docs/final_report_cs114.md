# Báo cáo Cuối kỳ Môn Máy học (CS114): Phát hiện Trộm điện từ Chuỗi Thời gian Tiêu thụ Điện SGCC

> [!NOTE]
> Tài liệu này tổng hợp đầy đủ, mạch lạc toàn bộ cơ sở phương pháp luận, quy trình kỹ thuật và **100% số liệu thực nghiệm đã chạy kiểm chứng trên Kaggle** xuyên suốt bộ 3 notebook chính thức: [1-eda.ipynb](../notebooks/1-eda.ipynb), [2-feature-engineering.ipynb](../notebooks/2-feature-engineering.ipynb) và [3-modeling.ipynb](../notebooks/3-modeling.ipynb). Nhóm có thể đưa trực tiếp cấu trúc, bảng biểu và lập luận dưới đây vào bản Word / LaTeX nộp cuối kỳ.

---

## Chương 1. Giới thiệu Bài toán và Tổng quan Bộ dữ liệu

### 1.1. Bối cảnh thực tiễn và động lực nghiên cứu
Trong vận hành lưới điện hiện đại, tổn thất điện năng được chia thành tổn thất kỹ thuật (tiêu hao tự nhiên trên đường dây, máy biến áp) và **tổn thất phi kỹ thuật (Non-Technical Losses — NTL)**, trong đó hành vi **trộm cắp điện năng** (câu móc trực tiếp trước công tơ, can thiệp cơ học/từ tính làm chậm vòng quay, ngắt tín hiệu đo đếm tạm thời) chiếm tỷ trọng lớn nhất. Kiểm tra hiện trường thủ công toàn diện trên hàng chục nghìn hộ tiêu thụ đòi hỏi chi phí nhân sự lớn nhưng tỷ lệ phát hiện trúng đích thấp. Sự phổ biến của hệ thống đo đếm thông minh (*Advanced Metering Infrastructure — AMI*) mở ra hướng tiếp cận dựa trên **Máy học (Machine Learning)**: khai thác trực tiếp chuỗi lịch sử tiêu thụ điện hằng ngày để sàng lọc và xếp hạng các hộ có dấu hiệu bất thường, giúp ngành điện tập trung nguồn lực thanh tra hiệu quả.

### 1.2. Phát biểu bài toán
- **Đầu vào (Input):** Chuỗi thời gian lượng điện tiêu thụ hằng ngày (đơn vị: `kWh/ngày`) của mỗi khách hàng trong giai đoạn gần 3 năm, được biến đổi thông qua quy trình tiền xử lý độc lập từng hộ thành véc-tơ đặc trưng dạng bảng $\mathbf{x}_i \in \mathbb{R}^{102}$.
- **Đầu ra (Output):** Nhãn phân loại nhị phân $y_i \in \{0, 1\}$, trong đó `FLAG = 0` biểu thị khách hàng sử dụng điện bình thường và `FLAG = 1` biểu thị khách hàng có hành vi trộm điện đã được xác nhận qua thanh tra thực tế.
- **Thách thức đặc thù của bài toán:**
  1. **Mất cân bằng lớp nghiêm trọng:** Tỷ lệ khách hàng trộm điện chỉ chiếm khoảng `8,53%` (xấp xỉ `1 : 10,7` so với lớp bình thường).
  2. **Tỷ lệ khuyết dữ liệu lớn và có cấu trúc:** Hơn 1/4 tổng số ô ghi nhận bị khuyết (`NaN`), pha trộn giữa công tơ hòa mạng muộn, lỗi truyền dẫn hệ thống và sự gián đoạn đo đếm có tương quan với hành vi gian lận; đồng thời tồn tại song song các ngày tiêu thụ bằng `0 kWh` thực sự.
  3. **Phân phối lệch phải mạnh và giá trị ngoại lai cực đoan:** Mức tiêu thụ trải rộng từ hộ dân cư nhỏ lẻ vài kWh/ngày đến các cơ sở sản xuất hàng trăm kWh/ngày và các điểm nhiễu vượt mức hàng trăm nghìn kWh/ngày.

### 1.3. Tổng quan bộ dữ liệu SGCC và làm sạch sơ bộ
Nghiên cứu sử dụng bộ dữ liệu thực tế công bố bởi **Tập đoàn Lưới điện Quốc gia Trung Quốc (State Grid Corporation of China — SGCC)**:
- **Kích thước bảng gốc:** `42.372` dòng (khách hàng) $\times$ `1.036` cột, bao gồm mã định danh `CONS_NO` (duy nhất 100%, `0` mã trùng), nhãn mục tiêu `FLAG` và `1.034` cột ngày theo định dạng `M/D/YYYY` đã tăng dần theo thời gian từ `01/01/2014` đến `31/10/2016`.
- **Kiểm tra tính toàn vẹn lịch và giá trị:** Đối chiếu với dải lịch đầy đủ `1.035` ngày trong giai đoạn `01/01/2014 – 31/10/2016` phát hiện bảng CSV gốc khuyết hoàn toàn cột ngày lịch **`18/09/2016`**. Quá trình ép kiểu số ghi nhận `0` ô lỗi định dạng và `0` giá trị âm (`< 0`). Toàn bảng có `878` dòng trùng chuỗi số liệu tiêu thụ nhưng mang mã `CONS_NO` khác nhau (chủ yếu là các hộ ngừng sử dụng dài ngày gồm chuỗi `0` và `NaN` hợp lệ), do đó được giữ nguyên.
- **Thống kê sơ bộ trên bảng gốc (`43.812.648` ô ngày):** Có `11.233.528` ô `NaN` (**`25,64%`**), tỷ lệ ô bằng `0 kWh` chiếm **`13,21%`** tổng số ô (**`17,77%`** trên các ô có ghi nhận); trên các ô hợp lệ, trung vị `P50 = 4,59 kWh`, phân vị `P99 = 69,79 kWh` và cực đại lên tới `Max = 800.003,32 kWh`.
- **Lọc khách hàng rỗng hoàn toàn:** Phát hiện **`5` khách hàng thiếu 100% lịch sử tiêu thụ** (`3` hộ `FLAG = 1`, `2` hộ `FLAG = 0`). Vì không tồn tại bất kỳ quan sát tiêu thụ nào để học hành vi, `5` dòng này được loại bỏ, thu được tập dữ liệu làm việc chuẩn gồm **`42.367` khách hàng** (`38.755` khách hàng bình thường — **`91,47%`** và `3.612` khách hàng trộm điện — **`8,53%`**).

---

## Chương 2. Kiến trúc Chống Rò rỉ Dữ liệu và Thước đo Đánh giá

### 2.1. Chiến lược chia tập cố định trước khi khám phá dữ liệu
Để triệt tiêu hoàn toàn nguy cơ **rò rỉ dữ liệu (Data Leakage)** giữa giai đoạn phân tích dữ liệu, lựa chọn đặc trưng, tinh chỉnh siêu tham số và đánh giá cuối kỳ, ngay sau bước lọc 5 khách hàng thiếu 100% tại [1-eda.ipynb](../notebooks/1-eda.ipynb), toàn bộ `42.367` khách hàng được chia phân tầng (*Stratified Split* theo `FLAG`, `RANDOM_STATE = 42`) thành 3 tập độc lập theo tỷ lệ **70% / 20% / 10%**, đồng thời khởi tạo sẵn **5-Fold Stratified Cross-Validation** chỉ riêng trên tập `Train` và khóa cứng vào tệp `data/processed/splits.csv`:

```mermaid
flowchart LR
    RAW["Raw SGCC CSV (42.372 x 1.036)"] --> CLEAN0["Lọc 5 KH thiếu 100% (42.367 KH)"]
    CLEAN0 --> SPLIT["Khóa cứng splits.csv (70/20/10 + 5-Fold CV)"]
    SPLIT -->|"Chỉ dùng Train (29.656 KH)"| EDA["1-eda.ipynb: Khám phá & Chốt ngưỡng tiền xử lý"]
    EDA --> FE["2-feature-engineering.ipynb: Ablation 5-Fold CV & Tạo 102 đặc trưng row-wise"]
    FE -->|"features.csv + splits.csv"| MOD["3-modeling.ipynb: Nested CV (Train) -> Chọn ngưỡng (Val) -> Báo cáo 1 lần (Test)"]
```

| Tập dữ liệu (`split`) | Số khách hàng | Tỷ trọng (%) | Số ca trộm (`FLAG=1`) | Tỷ lệ trộm (%) | Cột `cv_fold` | Vai trò nghiêm ngặt trong Pipeline |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **`train`** | `29.656` | `70,00%` | `2.528` | `8,52%` | `0, 1, 2, 3, 4` | Thực hiện 100% EDA, chạy Ablation Study, huấn luyện và chọn siêu tham số mô hình. |
| **`val`** | `8.474` | `20,00%` | `723` | `8,53%` | `-1` | Chọn ngưỡng phân loại tối ưu `F2`, kiểm tra Calibration/Brier score và phân tích lỗi. |
| **`test`** | `4.237` | `10,00%` | `361` | `8,52%` | `-1` | Giữ kín xuyên suốt quá trình phát triển; chỉ đánh giá báo cáo kết quả sau khi chốt mô hình & ngưỡng. |
| **Tổng cộng** | **`42.367`** | **`100,00%`** | **`3.612`** | **`8,53%`** | — | — |

### 2.2. Lựa chọn thước đo đánh giá chính (`F2-score`) và các thước đo bổ trợ
Trên tập dữ liệu có `91,48%` khách hàng bình thường, một bộ phân loại tầm thường dự đoán tất cả là `FLAG = 0` vẫn đạt `Accuracy = 91,48%` nhưng `Recall = 0%` (bỏ lọt 100% đối tượng trộm điện). Mặt khác, xét bài toán kinh tế – kỹ thuật của ngành điện:
- **Bỏ sót hộ trộm điện (*False Negative — FN*):** Hộ gian lận tiếp tục gây thất thoát sản lượng điện kéo dài qua nhiều kỳ hóa đơn và tiềm ẩn nguy cơ mất an toàn cháy nổ lưới điện hạ thế.
- **Báo nhầm hộ bình thường (*False Positive — FP*):** Phát sinh chi phí cử nhân viên kỹ thuật kiểm tra công tơ một lần, song nếu báo nhầm quá tràn lan sẽ vượt quá năng lực thanh tra hiện trường.

Do cần ưu tiên mạnh cho khả năng phát hiện trúng ca trộm (`Recall`) nhưng vẫn kiểm soát lượng báo động giả (`Precision`), nhóm chọn **`F2-score`** ($\beta = 2$, đặt trọng số cho `Recall` gấp $2^2 = 4$ lần `Precision`) trên lớp dương `FLAG = 1` làm **tiêu chí lựa chọn chính**:

$$F_2 = (1 + 2^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{2^2 \cdot \text{Precision} + \text{Recall}} = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}} = \frac{5\,\text{TP}}{5\,\text{TP} + 4\,\text{FN} + \text{FP}}$$

Vì các mô hình có thang xác suất đầu ra rất khác nhau dưới tác động của dữ liệu mất cân bằng và trọng số lớp, nhóm **không cố định ngưỡng mặc định `0,5`** mà quét ngưỡng tối ưu trên lưới `86` mức từ `0,05` đến `0,90` (bước nhảy `0,01`). Bên cạnh `F2-score`, hệ thống theo dõi đồng thời:
- Các chỉ số phụ thuộc ngưỡng: `Precision`, `Recall`, `F1-score` và 4 thành phần ma trận nhầm lẫn (`TP, FP, FN, TN`).
- Các chỉ số đánh giá chất lượng xếp hạng toàn cục không phụ thuộc ngưỡng: **`PR-AUC`** (tính chính xác bằng *Average Precision — AP* qua `average_precision_score`, rất nhạy với lớp thiểu số) và **`ROC-AUC`**.
- Chỉ số tham khảo chất lượng điểm xác suất trên tập `Val`: **`Brier score`** ($\frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$).

---

## Chương 3. Phân tích Khám phá Dữ liệu (EDA) trên Tập Huấn luyện

Toàn bộ phân tích dưới đây được thực hiện nghiêm ngặt chỉ trên **`29.656` khách hàng tập `Train`** (tỷ lệ ô thiếu chung `25,71%`) tại [1-eda.ipynb](../notebooks/1-eda.ipynb).

### 3.1. Diễn biến dữ liệu thiếu theo ngày và phát hiện lỗi hệ thống
1. **Phát hiện ngày lỗi hệ thống đơn lẻ `03/10/2014` (`10/3/2014`):**
   - Khi xếp hạng tỷ lệ thiếu theo từng cột ngày trên tập `Train`, ngày `03/10/2014` vọt lên **`99,97%`** (trong khi ngày cao thứ hai là `19/03/2014` chỉ ở mức `50,95%`). Đáng chú ý, chỉ có đúng `10` khách hàng có số liệu vào ngày `03/10/2014` trên toàn bộ tập `Train` và **cả `10/10` khách hàng này đều thuộc nhóm `FLAG = 1`** (`0` khách hàng `FLAG = 0`).
   - Đối chiếu chéo tuần lễ Quốc khánh Trung Quốc (`01/10 – 07/10`) qua 3 năm cho thấy ngày `03/10/2015` (`39,65%`) và `03/10/2016` (`1,70%`) hoàn toàn tương đồng với các ngày liền kề. Điều này chứng minh `03/10/2014` là **lỗi thu thập/lưu trữ hệ thống cục bộ trong 1 ngày** (nếu giữ lại có nguy cơ tạo tín hiệu nhiễu giả tạo), do đó quyết định **loại bỏ duy nhất cột `10/3/2014`**, giữ lại **`1.033` ngày sạch**.
2. **Bản chất của `162` ngày thiếu cao ($\ge 40\%$) còn lại và tín hiệu Quý 4/2015:**
   - Tổng cộng có `163` ngày có tỷ lệ thiếu $\ge 40\%$. Sau khi trừ ngày `03/10/2014`, `162` ngày còn lại tập trung vào 3 cụm: đầu năm `2014` (`73` ngày từ tháng 2 đến tháng 5 khi nhiều công tơ chưa lắp đặt/hòa mạng), `3` ngày tháng `08/2015` (`08–10/08/2015`, thiếu TB `43,99%`) và trọn giai đoạn **Quý 4/2015** (`86` ngày từ `04/10/2015` đến `31/12/2015`, thiếu TB `40,87% – 43,03%`).
   - Phân tích Heatmap Năm $\times$ Tháng chứng minh **dữ liệu thiếu không bắt nguồn từ thời tiết mùa đông**: tháng 11 và tháng 12 năm 2014 chính là hai tháng có tỷ lệ thiếu thấp nhất năm 2014 (`28,6%` và `29,4%`); sang ngày `01/01/2016`, tỷ lệ thiếu toàn cục sụt giảm bậc thang từ `~43%` xuống chỉ còn `~1–2%` nhờ đợt đồng bộ/hòa mạng công tơ diện rộng đầu năm 2016.
   - Đặc biệt, khảo sát sâu giai đoạn Quý 4/2015 (`04/10 – 31/12/2015`) trên tập `Train` bộc lộ tín hiệu phân tách lớp rất mạnh:

| Nhóm khách hàng trong giai đoạn Quý 4/2015 (`Train`) | Số khách hàng | Tỷ trọng (%) | Tỷ lệ trộm điện (%) |
| :--- | ---: | ---: | ---: |
| Chưa từng có dữ liệu trước năm 2016 (hòa mạng muộn) | `6.635` | `22,37%` | `9,42%` |
| **Đã hoạt động trước đó nhưng mất sạch dữ liệu Quý 4/2015** | **`5.035`** | **`16,98%`** | **`12,91%`** |
| Vẫn có dữ liệu ghi nhận trong Quý 4/2015 | `17.986` | `60,65%` | `6,97%` |

   - Việc nhóm đang hoạt động bị mất trắng dữ liệu Quý 4/2015 có tỷ lệ trộm **`12,91%`** (gần gấp đôi mức `6,97%` của nhóm bình thường) khẳng định việc xóa bừa bãi các cột ngày thiếu $\ge 40\%$ sẽ đánh mất thông tin hành vi quan trọng.
3. **So sánh theo lịch (Ngày thường, Cuối tuần, Lễ lớn) và cụm sự cố tháng 09/2016:**
   - Trên năm `2016` ổn định, tỷ lệ thiếu giữa ngày làm việc T2–T6 (`1,65%`), cuối tuần T7–CN (`1,57%`), Tết Nguyên Đán (`2,34%`) và Quốc khánh (`1,79%`) đều thấp tương đương nhau, song chênh lệch mức tiêu thụ trung vị giữa `FLAG = 1` và `FLAG = 0` trong các kỳ nghỉ lễ lớn hiện lên rất rõ (`8,92` vs `4,95 kWh` dịp Tết 2016; `9,21` vs `4,51 kWh` dịp Quốc khánh 2016).
   - Khi lọc Top 10 ngày thiếu cao nhất năm 2016, nổi bật cụm 3 ngày liên tiếp **`15–17/09/2016`** (thiếu chung `6,41% – 7,54%`, riêng nhóm `FLAG = 1` vọt lên **`17,68% – 19,82%`**) nằm ngay sát trước ngày bị khuyết cột `18/09/2016`. Để mô hình có khả năng tổng quát hóa sang thời kỳ mới, nhóm **không mã hóa cứng (hardcode) các ngày sự cố lịch sử cố định** mà thiết kế các đặc trưng tổng quát theo lịch lễ hằng năm và cờ đứt quãng dài.

### 3.2. Cấu trúc thiếu theo khách hàng và sự khác biệt bản chất với giá trị `0 kWh`
Trên ma trận `Train` sạch (`29.656 × 1.033`, tổng cộng `7.852.917` ô `NaN`):
- **Phân rã vị trí ô thiếu:** **`72,65%`** tổng số ô thiếu nằm ở **đầu chuỗi** (trước ngày công tơ bắt đầu ghi nhận lần đầu — không thể nội suy hai đầu); **`27,00%`** nằm ở **giữa chuỗi** (tạo thành `130.834` đợt đứt quãng, trong đó **`88,77%` số đợt kéo dài $\le 7$ ngày** gồm `76,0%` dài 1–3 ngày và `12,8%` dài 4–7 ngày); chỉ **`0,36%`** nằm ở **cuối chuỗi**.
- **Không gán `NaN = 0`:** Giá trị `0 kWh` phản ánh trạng thái không tiêu thụ điện thật (nhà bỏ trống, cơ sở nghỉ hoạt động) và xuất hiện **nhiều hơn ở khách hàng bình thường** (`FLAG = 0`: trung vị `0,58%`, trung bình `13,60%` số ngày) so với khách hàng trộm điện (`FLAG = 1`: trung vị `0,29%`, trung bình `8,28%`). Điền `NaN = 0` sẽ xóa nhòa ranh giới hai lớp và tạo các cú sụt giả tạo.
- **Không loại bỏ khách hàng thiếu dữ liệu nhiều:** Tỷ lệ trộm điện tăng vọt ở các hộ có tỷ lệ thiếu cao: thiếu $\ge 50\%$ (`7.838` KH $\to$ `10,88%` trộm), thiếu $\ge 80\%$ (`145` KH $\to$ **`19,31%`** trộm, gấp `2,27` lần nền), thiếu $\ge 90\%$ (`52` KH $\to$ **`25,00%`** trộm) và thiếu $\ge 95\%$ (`20` KH $\to$ **`30,00%`** trộm, gấp `3,52` lần nền).

### 3.3. Phân phối tiêu thụ, tính mùa vụ và ngưỡng cắt trần ngoại lai
- **So sánh mức tiêu thụ và biến động (trung vị theo khách hàng trên `1.033` ngày sạch):**

| Nhóm khách hàng (`Train`) | Tiêu thụ TB (`kWh`) | Trung vị (`kWh`) | Độ lệch chuẩn (`kWh`) | Cực đại `Max` (`kWh`) | Tỷ lệ thiếu (%) | Tỷ lệ ngày `= 0` (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0` — Bình thường** | `5,46` | `4,57` | `3,12` | `22,05` | `9,29%` | `0,58%` |
| **`1` — Trộm điện** | **`8,75`** | **`7,03`** | **`6,06`** | **`37,92`** | **`21,59%`** | **`0,29%`** |

- Chuỗi trung vị tiêu thụ theo ngày thể hiện rõ quy luật **mùa vụ 2 đỉnh hằng năm** (đỉnh cao nhất vào mùa Hè tháng 6–8 do nhu cầu làm mát và đỉnh thứ hai vào mùa Đông tháng 12–2 do nhu cầu sưởi ấm). Quan sát chuỗi cá nhân cho thấy hộ trộm điện thường có biên độ dao động thất thường, sụt giảm bậc thang hoặc tăng vọt cục bộ.
- **Xác định ngưỡng cắt trần ngoại lai (`OUTLIER_UPPER`):** Trên tập `Train`, phân vị `P99 = 70,28 kWh` và giá trị lớn nhất đạt `653.502,79 kWh`. Phân tích tỷ lệ trộm điện ở các nhóm khách hàng vượt ngưỡng cho thấy:
  - Nhóm vượt `> P99 (70,3 kWh)` (`2.229` KH): tỷ lệ trộm **`25,80%`** (gấp `3,03` lần nền).
  - Nhóm vượt `> 300 kWh` (`543` KH) và `> 500 kWh` (`412` KH): tỷ lệ trộm lần lượt đạt **`24,31%`** và **`17,23%`** (hộ tiêu thụ quy mô lớn có động cơ gian lận cao, tuyệt đối không cắt trần quá thấp).
  - Tuy nhiên từ ngưỡng **`> 1.000 kWh/ngày`** (`5.697` ô = `0,0250%` số ô hợp lệ, `280` KH), tỷ lệ trộm sụt mạnh về **`10,00%`** (`1,17` lần nền — chủ yếu là nhiễu ghi nhận công tơ công nghiệp/lỗi nhảy số). Do đó, nhóm chốt cắt trần tại **`OUTLIER_UPPER = 1000,0 kWh`**, đồng thời trích xuất riêng các biến đếm số ngày vượt `300 / 500 / 1.000 kWh` và `log1p(max_raw)` trước khi cắt để không mất thông tin quy mô.

---

## Chương 4. Tiền xử lý, Trích xuất Đặc trưng và Thực nghiệm Ablation

Tại [2-feature-engineering.ipynb](../notebooks/2-feature-engineering.ipynb), mọi phép tiền xử lý và tạo đặc trưng được thiết kế **độc lập theo từng hàng khách hàng (Row-wise)**, đảm bảo `0%` rò rỉ thông tin chéo giữa các khách hàng hay giữa `Train / Val / Test`.

### 4.1. Chiến lược điền khuyết hai tầng (Two-Tier Row-wise Imputation)
Sau khi loại cột `10/3/2014` (còn `1.033` ngày) và cắt trần tại `1.000,0 kWh` (`8.591` ô vượt ngưỡng trên toàn bộ `42.367` khách hàng), ma trận chuỗi thời gian được điền khuyết qua 2 tầng kế tiếp cho từng khách hàng $i$:
1. **Tầng 1 — Nội suy tuyến tính khe ngắn giữa chuỗi (`np.interp`):** Chỉ áp dụng cho các đoạn `NaN` nằm kẹp giữa hai ngày có số liệu hợp lệ và có tổng độ dài liên tiếp $\le L$ ngày (`FILL_LIMIT_DAYS`). Trên toàn bộ `42.367` khách hàng với mốc chốt $L = 7$ ngày, tầng này khôi phục mượt mà **`376.990` ô (`3,37%` tổng số NaN)** mà không bóp méo xu hướng ngắn hạn.
2. **Tầng 2 — Điền trung vị cá nhân (`customer_median`):** Toàn bộ các ô `NaN` còn lại (bao gồm vùng đầu chuỗi chưa hòa mạng, các đợt đứt quãng dài $> 7$ ngày và cuối chuỗi) được điền bằng chính giá trị trung vị các ngày có số liệu của hộ đó — tổng cộng **`10.809.016` ô (`96,63%` tổng số NaN)**, đưa ma trận `cleaned.csv` (`42.367 × 1.035`) về miền giá trị sạch hoàn toàn `[0,0; 1000,0]` với `0` ô `NaN`.

### 4.2. Hệ thống đặc trưng trích xuất (Bộ A, Bộ B và Bộ C)
Từ cả ma trận gốc trước điền (nhóm chất lượng dữ liệu & lịch lễ) và chuỗi `1.033` ngày sau điền khuyết, nhóm xây dựng **8 nhóm chính cấu thành Bộ `B_Base+HolidayEvent` (`102` đặc trưng `float32`)**:

| Nhóm đặc trưng | Số biến | Các đặc trưng thành phần & Ý nghĩa hành vi |
| :--- | :---: | :--- |
| **1. Thống kê phân phối** | `17` | `mean`, `median`, `std`, `min`, `max`, `q10, q25, q75, q90, q95`, `iqr`, độ lệch `skew`, hệ số biến thiên `cv`, `mean_to_median_ratio`, biến đổi nén lệch phải `log1p_{mean, median, std}`. |
| **2. Không / ít tiêu thụ** | `3` | `zero_ratio_clean`, `low_ratio_clean` (`< 1 kWh`), `max_zero_streak_clean` sau điền khuyết. |
| **3. Xu hướng & theo năm** | `19` | Trung bình đầu/cuối kỳ (`first_90_mean`, `recent_{90,30,7}_mean`), `recent30_first90_log_diff`, `recent90_to_total_ratio`, độ dốc hồi quy tuyến tính `trend_slope`, TB 4 phân đoạn đều (`seg1..4_mean`), mức sụt lớn nhất giữa các đoạn `segment_largest_drop`, thống kê từng năm `mean/std_{2014,2015,2016}`, `log_diff_2016_2015`. |
| **4–5. Biến động ngày & tự tương quan** | `10` | `mean_abs_daily_change`, `std_daily_change`, `max_abs_daily_change`, tỷ lệ ngày sụt đột ngột `drop_ratio` (`>50%` & `>5 kWh`), tăng đột biến `spike_ratio` (`>2x` & `>5 kWh`), tần suất bật/tắt `zero_switch_ratio`, `high_zscore_ratio` (`> mean + 2*std`), `low_relative_ratio` (`< 0,2*median`), tự tương quan ngày kề và chu kỳ tuần `autocorr_lag{1, 7}`. |
| **6. Cửa sổ trượt, tháng, mùa & cuối tuần** | `28` | Thống kê trượt đa độ phân giải `roll{7,30,90}_{mean_max, mean_min, mean_std, std_mean, std_max}` (`15` biến), biến thiên theo tháng `monthly_mean_{max, min, std}`, `monthly_max_to_min_ratio`, mùa Hè (T6–8) / Đông (T12–2) / Xuân–Thu (`summer/winter/mild_mean`, tỷ số mùa), trong tuần vs cuối tuần (`weekday/weekend_mean`, tỷ số & chênh lệch log). |
| **7. Chất lượng dữ liệu gốc** | `14` | Trích trực tiếp trước khi điền: `missing_ratio_raw`, `max_missing_streak_raw`, `missing_ratio_{2014,2015,2016}`, `zero_ratio_{total, observed}_raw`, `max_zero_streak_raw`, cờ hộ ít hoạt động `is_inactive_raw` ($\ge 80\%$ ngày 0), `outlier_ratio_1000_raw`, `log1p_max_consumption_raw`, `log1p_outlier_count_{300,500,1000}_raw`. |
| **8. Lễ lớn & đứt quãng tổng quát** | `5` | *(Nhóm mở rộng từ Bộ A `97` cột lên Bộ B `102` cột)*: `holiday_to_normal_ratio` (Tết Nguyên Đán + Quốc khánh / ngày thường), `cny_to_normal_ratio`, `holiday_missing_ratio`, cờ đứt quãng giữa chuỗi dài `has_long_inside_dropout` ($\ge 30$ ngày), cờ hòa mạng muộn `is_late_onboarded` (thiếu đầu $\ge 365$ ngày). |
| **9. Đặc trưng tương tác** | `6` | Tỷ số đỉnh/nền và tích chéo đa chiều: `max_to_mean_ratio`, `q95_to_median_ratio`, `std_to_median_ratio`, `missing_x_zero_ratio`, `outlier500_x_volatility`, `missing_x_recent_drop`. |

Ngoài ra, nhóm khảo sát đối chứng **Bộ `C_Base+HolidayEvent+ObsFlags` (`109` cột)** khi ghép thêm `7` biến thống kê thuần trên ngày có quan sát (`obs_mean, obs_std, obs_iqr, obs_cv, obs_mean_abs_diff`) và 2 cờ ngưỡng thiếu cao (`is_missing_ge_80`, `is_missing_ge_90`).

### 4.3. Kết quả Thực nghiệm Ablation Study trên 5-Fold CV (`Train`)
Sử dụng 2 mô hình đại diện tham số cố định (`Pipeline(StandardScaler + LogisticRegression(C=1.0, balanced))` và `LGBMClassifier(n_estimators=300, lr=0.05, num_leaves=31, balanced)`) trên 5 fold của `Train` (chấm ngưỡng OOF của fold $k$ từ 4 fold $\ne k$):

#### Thí nghiệm 1: Kiểm chứng phương án lọc cột ngày (cố định nội suy `7` ngày, Bộ `A_Base` `97` cột)

| Mô hình | Phương án lọc cột ngày | Số cột ngày | F2 CV (TB ± std) | Precision | Recall | PR-AUC | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg** | 1. Giữ đủ `1.034` cột gốc | `1.034` | `0,4531 ± 0,0084` | `0,1879` | `0,7002` | `0,3038` | `0,7784` |
| **LogReg** | **2. Chỉ bỏ ngày lỗi `03/10/2014` (Chốt)** | **`1.033`** | **`0,4540 ± 0,0087`** | **`0,1901`** | **`0,6958`** | **`0,3034`** | **`0,7782`** |
| **LogReg** | 3. Bỏ cả `163` cột thiếu $\ge 40\%$ | `871` | `0,4510 ± 0,0113` | `0,1816` | `0,7172` | `0,2942` | `0,7737` |
| **LightGBM** | 1. Giữ đủ `1.034` cột gốc | `1.034` | `0,5207 ± 0,0129` | `0,2724` | `0,6752` | `0,4638` | `0,8371` |
| **LightGBM** | **2. Chỉ bỏ ngày lỗi `03/10/2014` (Chốt)** | **`1.033`** | **`0,5144 ± 0,0090`** | **`0,2703`** | **`0,6685`** | **`0,4610`** | **`0,8351`** |
| **LightGBM** | 3. Bỏ cả `163` cột thiếu $\ge 40\%$ | `871` | `0,5067 ± 0,0178` | `0,2719` | `0,6472` | `0,4408` | `0,8239` |

*Kết luận TN1:* Loại bỏ toàn bộ `163` cột thiếu $\ge 40\%$ làm suy giảm rõ rệt cả `F2` lẫn `PR-AUC` trên cả hai họ mô hình (LightGBM mất `-0,0202` PR-AUC và độ lệch chuẩn tăng gấp đôi lên `0,0178`), xác nhận định lượng phát hiện từ EDA. Phương án bỏ duy nhất cột lỗi hệ thống `03/10/2014` (`1.033` cột) giúp LogReg đạt đỉnh `0,4540` và giảm phương sai giữa các fold của LightGBM từ `0,0129` xuống `0,0090`.

#### Thí nghiệm 2: Khảo sát lưới `4` mốc nội suy `{0, 7, 14, 30}` ngày $\times$ `3` bộ đặc trưng `{A, B, C}` trên `1.033` ngày sạch
Tỷ trọng ô `NaN` được nội suy ở vùng giữa trên `Train` tăng dần nhẹ theo ngưỡng: `0d` (`0` ô — `0,00%`), **`7d` (`263.555` ô — `3,36%`)**, `14d` (`313.265` ô — `3,99%`), `30d` (`370.985` ô — `4,72%`). Các cấu hình tiêu biểu từ `24` lượt chạy:

| Mô hình | Mốc nội suy | Bộ đặc trưng | Số cột | F2 CV (TB ± std) | Precision | Recall | PR-AUC | ROC-AUC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | `0` ngày | `A_Base` *(Nền)* | `97` | `0,5243 ± 0,0086` | `0,2930` | `0,6539` | `0,4596` | `0,8345` |
| **LightGBM** | `7` ngày | `A_Base` | `97` | `0,5144 ± 0,0090` | `0,2703` | `0,6685` | `0,4610` | `0,8351` |
| **LightGBM** | **`7` ngày** | **`B_Base+HolidayEvent` *(Chốt)*** | **`102`** | **`0,5233 ± 0,0174`** | **`0,2713`** | **`0,6820`** | **`0,4752`** | **`0,8391`** |
| **LightGBM** | `14` ngày | `B_Base+HolidayEvent` | `102` | `0,5260 ± 0,0187` | `0,2763` | `0,6820` | `0,4727` | `0,8402` |
| **LightGBM** | `30` ngày | `B_Base+HolidayEvent` | `102` | `0,5272 ± 0,0186` | `0,2708` | `0,6915` | `0,4725` | `0,8390` |
| **LightGBM** | `7` ngày | `C_Base+HolidayEvent+ObsFlags` | `109` | `0,5310 ± 0,0144` | `0,2982` | `0,6598` | `0,4706` | `0,8383` |
| **LogReg** | `0` ngày | `A_Base` *(Nền)* | `97` | `0,4551 ± 0,0114` | `0,1951` | `0,6832` | `0,3046` | `0,7796` |
| **LogReg** | **`7` ngày** | **`B_Base+HolidayEvent` *(Chốt)*** | **`102`** | **`0,4529 ± 0,0055`** | **`0,2047`** | **`0,6519`** | **`0,3074`** | **`0,7787`** |
| **LogReg** | `0` ngày | `C_Base+HolidayEvent+ObsFlags` | `109` | `0,4575 ± 0,0116` | `0,1912` | `0,7021` | `0,3168` | `0,7813` |

*Lập luận chốt cấu hình đầu ra:* Việc bổ sung 5 đặc trưng Lễ lớn & Đứt quãng tổng quát (từ Bộ `A` sang Bộ `B`) giúp tăng vọt chất lượng xếp hạng `PR-AUC` của LightGBM ở mọi mốc nội suy (từ `0,4596–0,4632` lên **`0,4725–0,4752`**). Cấu hình **`FILL_LIMIT_DAYS = 7` ngày + Bộ `B_Base+HolidayEvent` (`102` cột)** đạt **đỉnh `PR-AUC` cao nhất toàn cục trên LightGBM (`0,4752`)**, độ ổn định cao nhất trên LogReg (`std = 0,0055`), khớp tự nhiên với quy luật `88,77%` khe thiếu giữa chuỗi $\le 7$ ngày và tránh trùng lặp biến `obs_*` với các thống kê sau điền (7 biến mở rộng của Bộ `C` vẫn được lưu vào `quality_features.csv` phục vụ phân tích lỗi).

### 4.4. Kiểm định hậu kiểm sau điền khuyết và phân tích đặc trưng
- **Bảo toàn cấu trúc phân tách lớp:** Trên tập `Train`, tỷ số trung vị giữa nhóm trộm điện và nhóm bình thường (`FLAG=1 / FLAG=0`) giữ ổn định cao trước và sau khi điền khuyết: đối với `Mean` là **`1,61x -> 1,56x`** (`8,7374 / 5,4394` $\to$ `8,1862 / 5,2336`), đối với `Std` là **`1,94x -> 1,89x`** (`6,0478 / 3,1197` $\to$ `4,9344 / 2,6084`). Biểu đồ mật độ KDE trước và sau điền chồng khít, chứng tỏ phương pháp điền 2 tầng không làm biến dạng phân phối gốc.
- **Sức mạnh phân tách đơn biến (Univariate ROC-AUC trên `Train`):** Dẫn đầu trong `102` đặc trưng là nhóm biên độ dao động trượt và cực đại tiêu thụ: `roll30_std_max` (**`0,7003`**), `roll90_std_max` (**`0,7002`**), `max` (**`0,6988`**), `log1p_max_consumption_raw` (**`0,6988`**), `roll7_std_max` (**`0,6980`**), `roll7_mean_std` (**`0,6964`**) — tất cả đều mang chiều giá trị cao hơn ở `FLAG = 1`.
- **Cảnh báo đa cộng tuyến:** Ma trận tương quan Pearson trên `Train` ghi nhận **`168` cặp đặc trưng có `|r| > 0,95`** (do sự kết hợp các thống kê phân vị, trung bình năm/phân đoạn và cửa sổ trượt đa mức 7/30/90 ngày). Đặc tính này hầu như không gây hại cho mô hình cây quyết định (RF, LightGBM) nhưng đòi hỏi chuẩn hóa và điều chuẩn chặt chẽ khi huấn luyện Logistic Regression.

---

## Chương 5. Xây dựng Mô hình, Chọn Ngưỡng và Đánh giá Thực nghiệm

Tại [3-modeling.ipynb](../notebooks/3-modeling.ipynb), cả 3 mô hình đại diện cho 3 họ thuật toán khác nhau (**Tuyến tính có điều chuẩn** — `Logistic Regression`, **Bagging cây song song** — `Random Forest`, và **Gradient Boosting cây tuần tự theo lá** — `LightGBM`) được huấn luyện và so sánh công bằng trên đúng `102` đặc trưng của `features.csv` và bộ chia `splits.csv`.

### 5.1. Cơ chế chấm Nested Threshold 5-Fold CV và chọn ngưỡng trên Val
Để loại bỏ ngay cả rò rỉ nhỏ từ việc chọn ngưỡng trên OOF của tập `Train` khi so sánh các siêu tham số, bước Modeling áp dụng quy trình **Nested Threshold 5-Fold CV**:
- Ở mỗi lượt đánh giá fold ngoài $k \in \{0, 1, 2, 3, 4\}$, dành riêng fold nội bộ $m = (k + 1) \bmod 5$ để chọn ngưỡng: mô hình bản nháp được fit trên **3 fold còn lại** ($\text{fold} \notin \{k, m\}$), dự đoán xác suất trên fold $m$ và quét lưới `TH_GRID` tìm ngưỡng $t_k^*$ tối ưu `F2-score`.
- Sau khi khóa $t_k^*$, mô hình được **fit lại trên đủ 4 fold huấn luyện** ($\text{fold} \ne k$) và áp ngưỡng $t_k^*$ để chấm điểm độc lập trên fold $k$. *(Lưu ý: Do cách chọn ngưỡng nội bộ này nghiêm ngặt hơn cách chấm OOF ở bước Ablation nên không so sánh ngang trị tuyệt đối điểm CV giữa hai notebook).*
- Cấu hình siêu tham số tốt nhất của từng mô hình và mô hình chiến thắng chung cuộc được quyết định hoàn toàn bởi **`F2_cv_mean` cao nhất trên `Train`**. Sau đó, mỗi mô hình đại diện được huấn luyện lại trên toàn bộ `29.656` khách hàng `Train` (không gộp `Val`) và quét `TH_GRID` trên `8.474` khách hàng `Val` để chốt ngưỡng cuối cùng trước khi mở tập `Test`.

### 5.2. Mô hình Baseline: Logistic Regression (`LogReg`)
- **Cấu hình:** `Pipeline([StandardScaler(), LogisticRegression(C=1.0, penalty="l2", class_weight="balanced", max_iter=3000, random_state=42)])`. Bộ chuẩn hóa `StandardScaler` chỉ được fit bên trong dữ liệu huấn luyện của từng lượt lặp.
- **Kết quả CV & Val:** Đạt `F2_cv_mean = 0,4534 ± 0,0063` (`Precision CV = 0,1905`, `Recall CV = 0,6950`, `PR-AUC CV = 0,3071`, `ROC-AUC CV = 0,7786`). Trên tập `Val`, ngưỡng tối ưu đạt **`0,48`**, mang lại `F2 Val = 0,4508` (`Precision = 0,1845`, `Recall = 0,7054`, `TP = 510`, `FP = 2.254`, `FN = 213`).
- **Phân tích hệ số và tác động của đa cộng tuyến:** Top 5 đặc trưng có độ lớn hệ số chuẩn hóa $|\beta_j|$ cao nhất gồm: `roll30_std_mean` (`+3,7926`, Odds Ratio `44,37`), `roll7_mean_std` (`-2,0630`, OR `0,13`), `seg4_mean` (`+1,7367`, OR `5,68`), `roll7_std_mean` (`-1,6843`, OR `0,19`) và `max_missing_streak_raw` (`+1,6165`, OR `5,04`). Sự xuất hiện đan xen dấu dương lớn (`+3,79`) của dao động 30 ngày và dấu âm lớn (`-2,06`, `-1,68`) của dao động 7 ngày — dù xét đơn biến cả hai đều dương ở lớp trộm — là minh chứng thực nghiệm điển hình cho hiện tượng **bù trừ hệ số khi tồn tại `168` cặp biến đa cộng tuyến cao (`|r| > 0,95`)** dưới điều chuẩn bậc hai `L2`. Ngoài ra, giả định biên quyết định siêu phẳng tuyến tính khiến `LogReg` phải đánh đổi tới `2.254` ca báo nhầm trên `Val` để duy trì `Recall ~ 70,5%`.

### 5.3. Mô hình Chính 1: Random Forest (`RandomForest`)
- **So sánh 4 cấu hình trên 5-Fold CV (`max_features = "sqrt"`, `random_state = 42`):**

| Config ID | `n_estimators` | `max_depth` | `min_samples_leaf` | `class_weight` | F2 CV (TB ± std) | PR-AUC CV | ROC-AUC CV |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `0` | `100` | `None` | `1` | `None` | `0,4741 ± 0,0123` | `0,3687` | `0,8010` |
| `1` | `200` | `10` | `10` | `balanced_subsample` | `0,4806 ± 0,0134` | `0,3580` | `0,8062` |
| `2` | `200` | `20` | `5` | `balanced` | `0,4805 ± 0,0189` | `0,3718` | `0,8076` |
| **`3` *(Chọn)*** | **`300`** | **`None`** | **`5`** | **`balanced_subsample`** | **`0,4807 ± 0,0171`** | **`0,3725`** | **`0,8088`** |

- **Kết quả Val & Giải thích đặc trưng:** Cấu hình `3` được chọn và đạt ngưỡng tối ưu trên `Val` là **`0,24`** với `F2 Val = 0,4857` (`Precision = 0,2625`, `Recall = 0,6169`, giảm gần một nửa lượng báo nhầm so với LR xuống còn `FP = 1.253`). Top 5 đặc trưng giảm độ hỗn tạp Gini cao nhất gồm: `trend_slope` (`0,0292`), `missing_x_recent_drop` (`0,0266`), `max` (`0,0214`), `log1p_max_consumption_raw` (`0,0210`) và `roll7_mean_std` (`0,0210`).

### 5.4. Mô hình Chính 2: LightGBM (`LightGBM`)
- **So sánh 4 cấu hình trên 5-Fold CV (`importance_type = "gain"`, `random_state = 42`):**

| Config ID | `n_estimators` | `learning_rate` | `num_leaves` | `min_child_samples` | `class_weight` | F2 CV (TB ± std) | PR-AUC CV | ROC-AUC CV |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`0` *(Chọn)*** | **`300`** | **`0,05`** | **`31`** | **`20`** | **`None`** | **`0,5259 ± 0,0116`** | **`0,4873`** | **`0,8450`** |
| `1` | `300` | `0,05` | `31` | `20` | `balanced` | `0,5250 ± 0,0080` | `0,4744` | `0,8402` |
| `2` | `500` | `0,03` | `15` | `40` | `balanced` | `0,5240 ± 0,0135` | `0,4622` | `0,8399` |
| `3` | `500` | `0,03` | `31` | `40` | `balanced` | `0,5201 ± 0,0143` | `0,4791` | `0,8401` |

- **Kết quả Val & Giải thích đặc trưng:** Cấu hình `0` (không nhân trọng số lớp khi học cây mà giữ nguyên hàm mục tiêu log-loss tự nhiên, sau đó điều chỉnh qua ngưỡng `F2`) đạt cả `F2 CV` (`0,5259`), `PR-AUC CV` (`0,4873`) và `ROC-AUC CV` (`0,8450`) cao nhất với thời gian huấn luyện chỉ ~33 giây cho cả 5 fold. Trên `Val`, tại ngưỡng **`0,11`**, LightGBM đạt **`F2 Val = 0,5328`**, `Precision = 0,3187`, `Recall = 0,6404` (`TP = 463`, `FP = 990`, `FN = 260`). Top 5 đặc trưng đóng góp tổng mức giảm sai số (*Gain*) lớn nhất gồm: `trend_slope` (`9.526,1`), `max_missing_streak_raw` (`7.494,9`), `missing_ratio_2014` (`3.972,4`), `missing_x_recent_drop` (`3.818,2`) và `missing_ratio_2016` (`3.686,9`). Sự hội tụ của cả Random Forest và LightGBM vào `trend_slope`, `missing_x_recent_drop`, `max_missing_streak_raw`, `roll7_std_max` và `summer_to_mild_ratio` khẳng định xu hướng biến thiên dài hạn kết hợp hành vi đứt quãng đo đếm là dấu hiệu nhận diện trộm điện mạnh nhất.

### 5.5. Kiểm tra Calibration, Brier Score và lý giải sự khác biệt ngưỡng tối ưu
Trước khi mở tập `Test`, nhóm đối chiếu đường cong hiệu chỉnh xác suất (*Calibration Curve* chia 10 nhóm phân vị trên `Val`) và `Brier score`:
- **`LogReg` (`Brier = 0,1864`, ngưỡng chọn `0,48`):** Do sử dụng `class_weight = "balanced"`, hàm mất mát phóng đại trọng số lớp trộm gấp ~10,7 lần, đẩy phân phối điểm dự đoán dạt mạnh về vùng `0,4 – 0,6` (cao hơn nhiều tỷ lệ thực tế `8,53%`), dẫn đến `Brier score` lớn và ngưỡng tối ưu nằm gần `0,48`.
- **`RandomForest` (`Brier = 0,0708`, ngưỡng chọn `0,24`):** Trung bình cộng xác suất của 300 cây dùng `balanced_subsample` tạo phân phối điểm tập trung hơn, đưa ngưỡng tối ưu về `0,24`.
- **`LightGBM` (`Brier = 0,0576`, ngưỡng chọn `0,11`):** Vì cấu hình thắng có `class_weight = None`, xác suất dự đoán được hiệu chỉnh tự nhiên rất sát với tần suất thực nghiệm (đường Calibration bám sát đường chéo lý tưởng nhất, `Brier score` thấp nhất `0,0576`). Với tỷ lệ nền `p_0 \approx 8,5\%` và công thức $F_2$ ưu tiên `Recall` gấp 4 lần `Precision`, ngưỡng lý thuyết tối ưu Bayes của một xác suất được hiệu chỉnh tốt nằm ngay vùng thấp quanh **`0,11`** (thay vì `0,50`).
- **Quyết định chốt trước Test:** Dựa trên `F2_cv_mean` cao nhất trên `Train` (`0,5259 > 0,4807 > 0,4534`), **LightGBM (Config 0, ngưỡng `0,11`)** được khóa làm mô hình chính thức vào tệp `choices.json`.

### 5.6. Kết quả đánh giá độc lập trên tập Test (`4.237` khách hàng, `361` ca trộm)

| Mô hình | Ngưỡng (từ Val) | F2 CV (±std) | F2 Val | **F2 Test** | Precision Test | Recall Test | F1 Test | PR-AUC (AP) Test | ROC-AUC Test | TP / FP / FN / TN (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg** *(Baseline)* | `0,48` | `0,4534 ± 0,0063` | `0,4508` | **`0,4590`** | `0,1920` | `0,7036` | `0,3017` | `0,3133` | `0,7821` | `254 / 1.069 / 107 / 2.807` |
| **RandomForest** *(Config 3)* | `0,24` | `0,4807 ± 0,0171` | `0,4857` | **`0,4842`** | `0,2637` | `0,6122` | `0,3686` | `0,3771` | `0,8092` | `221 / 617 / 140 / 3.259` |
| **LightGBM** *(Config 0 — Chọn)* | **`0,11`** | **`0,5259 ± 0,0116`** | **`0,5328`** | **`0,5331`** | **`0,3226`** | **`0,6371`** | **`0,4283`** | **`0,4726`** | **`0,8564`** | **`230 / 483 / 131 / 3.393`** |

**Nhận định kết quả thực nghiệm trên Test:**
1. **Tính nhất quán và không quá khớp (Zero Overfitting):** Điểm `F2` của cả ba mô hình giữ độ ổn định rất cao xuyên suốt ba tập `CV -> Val -> Test` (riêng LightGBM đạt `0,5259 -> 0,5328 -> 0,5331`), xác nhận quy trình khóa bộ chia và tách ngưỡng trên `Val` hoạt động chuẩn xác.
2. **Bước nhảy vọt toàn diện của LightGBM:** So với Baseline `LogReg`, LightGBM cải thiện **`+0,0741` điểm `F2`** (`+16,1%` tương đối), tăng **`+0,1593` điểm `PR-AUC`** (`0,3133 -> 0,4726`, gấp `5,5` lần mức ngẫu nhiên `0,0852`) và đạt `ROC-AUC = 0,8564`.
3. **Hiệu quả vận hành thanh tra thực tế:** Trên `4.237` khách hàng tập `Test`, LightGBM khoanh vùng `713` hộ nghi vấn, qua đó **bắt trúng `230 / 361` hộ trộm điện (`Recall = 63,71%`)** với tỷ lệ trúng đích gần **1 trên 3 lần kiểm tra (`Precision = 32,26%`, cao gấp `3,8` lần kiểm tra ngẫu nhiên)**. Đặt cạnh Random Forest, LightGBM vừa phát hiện nhiều hơn `9` hộ gian lận thực sự vừa cắt giảm được `134` cuộc kiểm tra nhầm; đặt cạnh Logistic Regression, dù LR bắt thêm `24` ca nhưng phải trả giá bằng việc cử nhân viên đi kiểm tra nhầm thêm tới **`586` hộ bình thường** (`1.069` vs `483` ca `FP`).

### 5.7. Phân tích lỗi chuyên sâu trên tập Val (Slice-based Error Analysis)
Ghép kết quả dự đoán trên `Val` (`8.474` KH) của mô hình LightGBM với metadata gốc trong `quality_features.csv`:

| Lát cắt tỷ lệ thiếu gốc (`Val`) | Số khách hàng | Số ca trộm | `TP` | `FP` | `FN` | Precision | Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`0 – 20%`** (Dữ liệu đầy đủ) | `5.182` | `367` | `231` | `484` | `136` | `0,3231` | `0,6294` |
| **`> 20 – 50%`** (Thiếu trung bình) | `1.098` | `125` | `99` | `150` | `26` | **`0,3976`** | **`0,7920`** |
| **`> 50 – 80%`** (Thiếu nhiều) | `2.166` | `225` | `130` | `344` | `95` | `0,2743` | `0,5778` |
| **`> 80%`** (Thiếu rất nặng) | `28` | `6` | `3` | `12` | `3` | `0,2000` | `0,5000` |

- **Hành vi theo loại kết quả (`TP / FP / FN / TN`):** Nhóm phát hiện đúng **`TP` (`463` ca)** có tỷ lệ từng đứt quãng giữa chuỗi $\ge 30$ ngày cao nhất (`has_long_inside_dropout = 38,66%`). Ngược lại, nhóm bị bỏ sót **`FN` (`260` ca)** tập trung mạnh vào các công tơ **hòa mạng muộn (`is_late_onboarded = 35,38%`, cao gấp đôi mức `17,28%` của `TP`)**: do công tơ mới lắp từ năm 2016 nên lịch sử quan sát ngắn, thiếu nền tham chiếu năm 2014–2015 để nhận diện độ dốc sụt giảm dài hạn (`trend_slope`). Trong khi đó, các ca báo nhầm điểm rất cao (như mã `32C74C931A7667CD74A47C88CEAC2920`, `score = 0,8707`) thường là hộ bình thường nhưng có đợt gián đoạn ghi nhận dài hoặc thay đổi đột ngột quy mô sinh hoạt/kinh doanh; còn ca bỏ sót điểm cực thấp (`4FE98D7CDB3C154277234AF6F4BF82EE`, `score = 0,0034`) có đường tiêu thụ đều đặn, ít biến động ngắn hạn (khả năng gian lận tinh vi từ đầu trước khi lắp công tơ).

---

## Chương 6. Kết luận, Giới hạn và Hướng phát triển

### 6.1. Tổng kết đóng góp chính
1. Xây dựng thành công pipeline phát hiện trộm điện hoàn chỉnh và **không rò rỉ dữ liệu** trên `42.367` khách hàng bộ dữ liệu SGCC, kết hợp chặt chẽ phân tích nghiệp vụ dữ liệu thiếu/ngoại lai với kiểm chứng định lượng bằng Ablation Study.
2. Thiết kế bộ **`102` đặc trưng đa tầng (`B_Base+HolidayEvent`)** kết hợp điền khuyết 2 tầng độc lập từng hộ (`np.interp <= 7 ngày` + `customer_median`), bảo toàn nguyên vẹn tỷ lệ phân tách lớp và nâng `PR-AUC` vượt trội so với đặc trưng thống kê cơ bản.
3. Đối sánh công bằng 3 mô hình trên cơ chế Nested CV chọn ngưỡng nội bộ; mô hình **LightGBM** được chọn đạt **`F2 Test = 0,5331`**, **`PR-AUC = 0,4726`**, **`ROC-AUC = 0,8564`**, cân bằng hiệu quả giữa khả năng bắt trúng `63,71%` số hộ gian lận và giảm mạnh chi phí thanh tra nhầm.

### 6.2. Các giới hạn thực nghiệm cần lưu ý minh bạch
- Bộ dữ liệu SGCC chỉ cung cấp chuỗi tổng điện năng tiêu thụ theo ngày của một đơn vị lưới điện mà không đi kèm thông tin loại hình phụ tải (hộ gia đình, cửa hàng hay xưởng sản xuất), thông tin địa lý/trạm biến áp hay điện áp/dòng điện tức thời, khiến các biến đổi hợp pháp về quy mô sử dụng điện khó tách biệt hoàn toàn với hành vi câu móc điện (`Precision Test = 32,26%`).
- Mô hình `Logistic Regression` mới dừng ở vai trò baseline chuẩn (`L2, C = 1.0`), chưa thực hiện lọc biến hoặc điều chuẩn thưa (`L1 / ElasticNet`) để triệt tiêu `168` cặp đa cộng tuyến. Đồng thời, tập `Test` trong cùng bộ chia chỉ được dùng để báo cáo kết quả cho cấu hình đã chốt; mọi mở rộng về sau nếu có cần đánh giá trên chiến lược kiểm định độc lập mới.

### 6.3. Hướng phát triển tiếp theo
1. **Tối ưu hóa mô hình theo phân khúc độ dài lịch sử:** Xây dựng nhánh mô hình hoặc bộ đặc trưng chuyên biệt chỉ tính trên cửa sổ hoạt động thực tế cho nhóm khách hàng hòa mạng muộn (`is_late_onboarded`) nhằm kéo giảm `35,38%` lượng ca bỏ sót `FN`, đồng thời đối chứng Bộ `C (109 cột)` trên quy trình Nested CV.
2. **Xử lý đa cộng tuyến và kết hợp mô hình lai (Hybrid Deep Learning + GBDT):** Áp dụng `ElasticNet` / chọn lọc đặc trưng theo cụm tương quan cho nhánh tuyến tính, hoặc kết hợp mạng CNN 1D / Temporal Attention học biểu diễn chuỗi 2D (Tuần $\times$ Ngày) ghép cùng các đặc trưng chất lượng dữ liệu gốc cho LightGBM.
3. **Bổ sung ngữ cảnh lưới điện (Contextual & Spatial Features):** Khi triển khai thực tế tại công ty điện lực, kết hợp tổn thất tổng tại trạm biến áp hạ thế (so sánh tổng điện đầu nguồn trạm với tổng công tơ nhánh) để khoanh vùng trạm có thất thoát trước khi xếp hạng hộ nghi vấn bằng LightGBM.

---

## Phụ lục. Danh mục Tệp Dữ liệu & Kết quả Chuẩn hóa của Dự án

- **Mã nguồn 3 Notebook chính thức (`notebooks/` & `notebooks_final/`):** `1-eda.ipynb` (`43` cell), `2-feature-engineering.ipynb` (`40` cell), `3-modeling.ipynb` (`67` cell).
- **8 tệp dữ liệu đầu ra giai đoạn Dữ liệu (`data/processed/`):** `splits.csv` (`42.367 × 4`), `features.csv` (`42.367 × 104`), `quality_features.csv` (`42.367 × 31`), `cleaned.csv` (`42.367 × 1.035`), `feature_info.csv` (`102 × 3`), `preprocessing.json`, `ablation_column_filter.csv`, `ablation_results.csv`.
- **22 tệp kết quả giai đoạn Modeling (`outputs/modeling/` trên Kaggle Output):** `choices.json`, `lr/rf/lgbm_cv_folds.csv`, `rf/lgbm_cv_results.csv`, `comparison_cv.csv`, `validation_metrics.csv`, `test_metrics.csv`, `lr_coefficients.csv`, `rf_importance.csv`, `lgbm_importance.csv`, `validation_error_analysis.csv`, 6 tệp dự đoán `*_val/test_predictions.csv` và 3 gói mô hình `*_model.joblib`.
