# Melbourne Housing — Data Analysis Pipeline

Đồ án giữa kỳ môn Lập trình Python về phân tích giá nhà Melbourne và dự đoán giá bằng mô hình hồi quy scikit-learn.

## 1. Dữ liệu và nguồn

Dự án dùng [Melbourne Housing Snapshot](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot) từ Kaggle (13.580 dòng × 21 cột). Dữ liệu ghi nhận thị trường Melbourne giai đoạn 2016–2017, do Tony Pino thu thập từ các tin đăng công khai trên Domain. Tệp CSV được tải thủ công vào `data/`. Giấy phép CC BY-NC-SA 4.0.

## 2. Cấu trúc dự án

| Đường dẫn | Nội dung |
|---|---|
| `data/melb_data.csv` | Dữ liệu gốc |
| `pipeline.py`, `train_model.py` | Làm sạch, phân tích và huấn luyện |
| `melbourne_data_analysis_pipeline.ipynb` | Notebook phân tích |
| `outputs/`, `models/` | Bảng kết quả, biểu đồ và mô hình đã huấn luyện |
| `report/` | Mã LaTeX, [báo cáo PDF](report/B%C3%A1o%20c%C3%A1o%20%C4%91%E1%BB%93%20%C3%A1n%20GK%20-%20L%E1%BA%ADp%20tr%C3%ACnh%20Python.pdf) và [Source Code.pdf](report/Source%20Code.pdf) |
| `tests/` | Kiểm thử |

## 3. Cài đặt môi trường

Chạy từ thư mục dự án. Môi trường ảo là tùy chọn.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Để tái lập kết quả với bộ phiên bản đã kiểm tra trên Python 3.13, cài từ `requirements-lock.txt` rồi chạy lại hai script.

## 4. Chạy pipeline Python

```powershell
python pipeline.py
```

Kết quả trong `outputs/` gồm `melb_data_clean.csv` (13.580 dòng × 27 cột), bảng chất lượng dữ liệu, bảng phân tích, biểu đồ và số liệu tổng hợp trong `report_metrics.csv`.

## 5. Chạy kiểm thử

```powershell
python -m pytest
```

Kiểm thử bao gồm quy tắc làm sạch, tỷ lệ chia tập, hàm đánh giá mô hình và tính nhất quán giữa các tệp kết quả.

## 6. Chạy notebook

Mở `melbourne_data_analysis_pipeline.ipynb` trong VS Code hoặc Jupyter từ thư mục dự án, rồi chạy các ô theo thứ tự.

## 7. Quy tắc xử lý dữ liệu

- Giữ nguyên CSV gốc. Loại dòng trùng hoàn toàn và dòng có giá thiếu hoặc không dương. Tệp hiện tại giữ đủ 13.580 dòng.
- Đọc `Date` theo ngày/tháng/năm, tạo `SaleYear` và `SaleMonth`, gắn cờ `*_was_missing` trước khi xử lý giá trị bất hợp lý.
- Chuyển số phòng hoặc diện tích xây dựng không dương, khoảng cách hoặc diện tích đất âm, năm xây dựng trước 1700 và tọa độ ngoài phạm vi thành giá trị thiếu.
- Đánh dấu thiếu cho `Landsize > 10.000` m² (26 dòng), `BuildingArea > 1.000` m² (8 dòng) và `Bathroom == 0` (34 dòng). Giữ diện tích đất bằng 0 và các giao dịch giá cao.
- Điền `Unknown` cho `CouncilArea` bị thiếu. Giữ giá trị thiếu của `BuildingArea` và `YearBuilt` trong phân tích mô tả.

## 8. Phạm vi phân tích

Kiểm tra chất lượng dữ liệu, mô tả giá bán, so sánh giá theo loại nhà, vùng, số phòng, khu ngoại ô và tháng bán, đồng thời phân tích tương quan giữa giá và các biến số. Xem biểu đồ phân tích `01`–`05`, biểu đồ chất lượng dữ liệu `08`–`09` và 5 nhận xét trong `outputs/findings.txt`.

## 9. Huấn luyện mô hình hồi quy

Sau khi chạy `pipeline.py`, chạy:

```powershell
python train_model.py
```

- Chia ngẫu nhiên train/validation/test theo tỷ lệ 64%/16%/20% với `random_state=42`.
- So sánh dự đoán theo giá trung vị, Ridge Regression và Random Forest. Ridge học trực tiếp trên `Price`. Random Forest học trên `log1p(Price)` và chuyển dự đoán về AUD. Pipeline học cách điền giá trị thiếu và mã hóa one-hot từ dữ liệu huấn luyện.
- Chọn mô hình có MAE thấp nhất trên validation, huấn luyện lại trên train + validation rồi đánh giá trên test bằng MAE, RMSE và R². Đối chiếu sai số giữa các tập trong `outputs/model_fit_check.csv`.

Random Forest được chọn, đạt MAE **156.203 AUD**, RMSE **265.501 AUD** và R² **0,823** trên tập test. MAE trên tập train sau khi huấn luyện lại là 73.066 AUD, cho thấy sai số tăng trên dữ liệu mới. Các chỉ số đo trên tập chia ngẫu nhiên của dữ liệu lịch sử Melbourne.

Mô hình và cấu hình được lưu trong `models/best_pipeline.joblib` và `models/model_metadata.json`. Xem các bảng `outputs/model_*metrics.csv`, `outputs/test_predictions.csv` và biểu đồ chẩn đoán `06`–`07` để tra cứu kết quả.

## 10. Biên dịch báo cáo LaTeX

Chạy cả hai script để tạo hình và số liệu trong `outputs/`, sau đó biên dịch hai lần bằng XeLaTeX.

```powershell
cd report
xelatex "Báo cáo đồ án GK - Lập trình Python.tex"
xelatex "Báo cáo đồ án GK - Lập trình Python.tex"
```

Báo cáo dẫn nguồn đến các tệp trong `outputs/`, gồm `report_metrics.csv` và `model_error_metrics.csv`. Phụ lục B đối chiếu với kết quả trước khi xử lý ngoại lai trong `outputs/doi_chung/`.
