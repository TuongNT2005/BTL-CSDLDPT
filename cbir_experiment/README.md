# Thực nghiệm CBIR: đọc đầu vào, chạy cấu hình, in bảng kết quả

Cả ba thực nghiệm chạy bằng lệnh trên terminal, không có giao diện Streamlit.
Chạy từ thư mục gốc của dự án:

```powershell
python -X utf8 cbir_experiment/run.py --show 5
python -X utf8 cbir_experiment/find_k.py
python -X utf8 cbir_experiment/compare_search.py
```

Lệnh cuối so sánh quét toàn bộ và lọc cụm TP trên cùng 100 truy vấn, cùng
cấu hình và cùng điểm tham chiếu. Bảng in nDCG@5, P@5, số ứng viên trung bình
và thời gian truy vấn trung bình. Thời gian không gồm khởi động ứng dụng.

## Thực nghiệm riêng để chọn số cụm TP

`find_k.py` thử số cụm bằng K-Medoids tự viết và chọn vùng Elbow trên chi
phí phân cụm. Nó dùng vector TP trong CSDL, không dùng truy vấn, điểm chấm
hay tiêu chí giữ top 5. Chạy từ thư mục này:

```powershell
python -X utf8 find_k.py
python -X utf8 find_k.py --apply
```

Các K cần thử nằm trong mảng `K_VALUES` ở đầu `find_k.py`, mặc định là
2, 3, ..., 100. Mỗi K phân cụm một lần, dùng mã khởi tạo cố định trong
`clustering.seed` của cấu hình; mã này chỉ giúp tái hiện lần chạy. Chi phí
là tổng khoảng cách `1 - điểm tương đồng TP min-max` tới đại diện gần nhất.
Kết quả chỉ lưu trong RAM; terminal chỉ in K, chi phí ước tính trên đường
nối hai đầu, chi phí thực và chi phí giảm bằng ước tính trừ thực tế. Hai
chi phí cùng thang đo gốc, không so sánh một giá trị chuẩn hóa với một
giá trị chưa chuẩn hóa. Không xuất tệp Excel hoặc CSV cho thực nghiệm K.
`--apply` chỉ ghi K đề xuất vào cấu hình demo. Sau đó chạy
`python code/build_database.py` ở thư mục gốc để dựng lại dữ liệu. Nếu không có
điểm Elbow rõ ràng thì giữ nguyên K. Xem `code/README.md` để biết quy tắc
nhận diện Elbow và các trường cấu hình phân cụm.

Các phần bên dưới mô tả thực nghiệm đặc trưng/trọng số bằng `run.py`,
vẫn tính điểm trên toàn bộ kho ảnh như trước.

Lệnh chạy một lần cho mỗi K với mã khởi tạo cố định bằng 0:

```powershell
python -X utf8 find_k.py --apply --seed 0
```

Chương trình thực hiện một luồng:

**3 CSV đầu vào + ảnh → chạy từng dòng cấu hình → 1 bảng xếp hạng.**

## Chạy chương trình

```powershell
Set-Location 'D:\project\BTL-CSDLDPT\cbir_experiment'
python -m pip install -r requirements.txt
python run.py
```

Chương trình in 20 dòng đầu trên terminal và lưu **toàn bộ kết quả** vào `output/summary.csv`. Mở CSV này để xem, lọc hoặc so sánh tất cả cấu hình. Không phát sinh biểu đồ hay các bảng kết quả phụ.

Muốn in tất cả dòng trên terminal:

```powershell
python run.py --show 0
```

Nếu kho ảnh đặt ở nơi khác:

```powershell
python run.py --gallery 'D:\duong_dan\wine_images'
```

## Ba đầu vào cần quan tâm

```text
cbir_experiment/
├── input/
│   ├── configurations.csv   # 1. Mỗi dòng là một cấu hình cần thử
│   ├── queries.csv          # 2. Danh sách 100 ảnh truy vấn
│   ├── grades.csv           # 3. Điểm tương đồng 0–3
│   └── query_images/        # Đủ 100 tệp ảnh truy vấn
├── output/
│   └── summary.csv          # Bảng kết quả duy nhất, tốt → kém
├── run.py                   # Điều phối ba bước chính
├── load_data.py             # Đọc và kiểm tra đầu vào
├── features.py              # Tiền xử lý, GCH/RCH/TP/LBP và so khớp
├── evaluate.py              # Công thức chỉ số đánh giá
├── tests/
│   └── test_experiment.py
├── requirements.txt
└── README.md

../wine_images/              # Kho 735 ảnh, giữ nguyên của dự án
```

### 1. Danh sách cấu hình: configurations.csv

Tệp đã **liệt kê sẵn 4.538 cấu hình có cả bốn trọng số lớn hơn 0**. Chương trình đọc và chạy từng dòng; không tự tìm, sinh thêm hoặc thay đổi cấu hình.

| Thành phần | Giá trị được liệt kê |
|---|---|
| GCH | HSV `[8,4,4]`, `[12,4,4]`, `[16,4,4]` |
| RCH | HSV `[8,4,4]`; 2, 3 hoặc 4 dải ngang |
| TP | 64, 128 hoặc 256 lát |
| LBP | Nửa dưới (`1/2`) hoặc hai phần ba dưới (`2/3`) |
| Trọng số trong lưới | Mỗi trọng số từ 0,1 đến 0,7, bước 0,1; tổng bốn trọng số bằng 1 |

Số cấu hình trong lưới: `3 × 3 × 3 × 2 × 84 = 4.536`.

Hai dòng đối chứng được thêm sẵn:

| Mã | GCH | RCH | TP | LBP | w_GCH | w_RCH | w_TP | w_LBP |
|---|---|---|---:|---|---:|---:|---:|---:|
| BASELINE | 8/4/4 | 8/4/4, 3 vùng | 128 | 2/3 | 0,15 | 0,35 | 0,30 | 0,20 |
| EQUAL | 8/4/4 | 8/4/4, 3 vùng | 128 | 2/3 | 0,25 | 0,25 | 0,25 | 0,25 |

Ý nghĩa các cột:

- `config_id`: mã duy nhất để tra lại cấu hình trong bảng kết quả.
- `gch_h/gch_s/gch_v`: số bin H, S, V của GCH.
- `rch_h/rch_s/rch_v`, `rch_regions`: số bin HSV và số vùng RCH.
- `tp_slices`: số lát cắt của TP.
- `lbp_fraction`: phần dưới của chai được dùng cho histogram LBP.
- `w_gch/w_rch/w_tp/w_lbp`: bốn trọng số.
- `note`: ghi chú, có thể để trống.

**Muốn chạy ít cấu hình hơn:** giữ nguyên dòng tiêu đề, xóa các dòng không muốn thử rồi chạy lại. Muốn thử giá trị khác, thêm một dòng đủ tham số và một mã mới. Mỗi dòng được giữ lại sẽ có đúng một dòng kết quả.

Danh sách hiện tại đã loại mọi dòng có trọng số bằng 0; giữ nguyên mã cấu hình của các dòng còn lại để dễ đối chiếu. Khi tự thêm dòng, giữ cả bốn trọng số dương và tổng bằng 1. Mã Python được giữ nguyên.

Tiền xử lý giữ cố định: ngưỡng nền trắng 240, phép đóng mặt nạ 7×7. LBP cơ bản dùng 8 láng giềng, bán kính 1, histogram 256 bin; chỉ thay vùng lấy histogram.

### 2. Danh sách truy vấn: queries.csv và query_images/

Có 100 ảnh JPEG, kích thước 480×640: **60 ảnh nội bộ, 40 ảnh ngoài kho**. Tất cả tệp đã được đặt trong `input/query_images/`.

| Cột | Ý nghĩa |
|---|---|
| query_id | Q001–Q100 |
| source_type | `internal` hoặc `external` |
| image_path | Đường dẫn tính từ thư mục `input/` |
| exclude_filename | Tên ảnh nguồn cần loại khỏi kết quả, chỉ có ở query nội bộ |

Ví dụ: Q001 lấy từ `champ_col8.jpg`, nên `exclude_filename=champ_col8.jpg`. Chương trình loại ảnh này trước khi xếp hạng. Nguồn `internal/external` dùng để kiểm tra dữ liệu, không làm nhãn tương đồng.

### 3. Điểm tham chiếu: grades.csv

Có đủ **73.440 cặp**: `60 × 734 + 40 × 735`. Mỗi dòng có bốn cột:

```csv
query_id,candidate_filename,grade,assessor_type
Q001,champ_cha8.jpg,3,ai_model_estimate
```

`candidate_filename` là tên ảnh trong kho. Không cần tra mã ảnh SHA hay một CSV danh mục khác.

| grade | Tương đồng ngoại hình tổng thể |
|---:|---|
| 0 | Không hoặc rất ít tương đồng |
| 1 | Có vài nét giống, tương đồng thấp |
| 2 | Tương đồng rõ, phù hợp làm kết quả truy xuất |
| 3 | Rất tương đồng |

Bảng điểm kế thừa lần chấm trước: **192 cặp AI xem trực tiếp** (`ai_visual_review`), **73.248 cặp mô hình ước lượng** (`ai_model_estimate`). Các mức ước lượng dùng DINOv2 riêng, hiệu chỉnh bằng nhận xét trực quan; không lấy điểm của GCH/RCH/TP/LBP đang thử làm đáp án. Đây là bộ tham chiếu AI tạm thời, chưa được người thật xác nhận.

Khi chấm lại, sửa `grade` và ghi đúng nguồn vào `assessor_type`, ví dụ `human`. Cột nguồn chấm phục vụ truy vết; không tham gia công thức xếp hạng. Ô trống là thiếu điểm và chương trình sẽ dừng, không tự điền 0.

## Đọc bảng tổng hợp

`output/summary.csv` có một dòng/cấu hình, gồm:

1. `rank`: hạng từ tốt đến kém.
2. Toàn bộ tham số và trọng số đã đọc từ `configurations.csv`.
3. `ndcg_at_5`, `precision_at_5`, `precision_at_10`, `precision_at_20`.

Sắp xếp giảm dần theo **nDCG@5**; khi bằng nhau lần lượt xét P@5, P@10, P@20, rồi mã cấu hình tăng dần. Bốn chỉ số đều là trung bình trên **cùng 100 query**, mỗi query có trọng số bằng nhau. Đây là bảng so sánh trên bộ truy vấn và bộ điểm hiện có.

- nDCG@5: gain `2^grade - 1`, discount `1/log2(rank+1)`. IDCG lấy năm điểm cao nhất trong toàn bộ ứng viên hợp lệ.
- P@k: xem điểm 2 hoặc 3 là phù hợp; mẫu số bằng k.
- Nếu query không có điểm dương, IDCG bằng 0 và nDCG của query đó bằng 0; chương trình in số query như vậy.
- Điểm thuật toán bằng nhau: giữ thứ tự ảnh theo SHA-256. Quy tắc này ổn định và không xét loại rượu.

## Cách đọc mã nguồn

Bắt đầu ở `run.py`, hàm `run_experiment()`:

1. Gọi `load_data.py` để đọc ba CSV và ảnh.
2. Gọi `prepare_similarities()` để trích xuất các đặc trưng cần dùng.
3. Duyệt `for ... in configs`: cộng điểm bốn đặc trưng theo trọng số của dòng đó.
4. Gọi `evaluate_scores()` để tính chỉ số, rồi sắp xếp và ghi một bảng kết quả.

`features.py` có hàm riêng cho từng đặc trưng: `extract_gch`, `extract_rch`, `extract_tp`, `extract_lbp`. Điểm tổng vẫn là:

`score = w_gch × sim_gch + w_rch × sim_rch + w_tp × sim_tp + w_lbp × sim_lbp`

Các cấu hình dùng cùng tham số sẽ dùng lại vector và ma trận tương đồng trong RAM. Điều này giảm tính toán lặp mà vẫn chạy đúng từng cấu hình có trong CSV. Chương trình không ghi thêm các tệp cache và không sử dụng CSDL của demo.

## Kiểm tra chương trình

```powershell
python -B -X utf8 -m unittest discover -s tests -v
```

Đã chạy đạt 11 kiểm thử về công thức, loại tự khớp, dữ liệu thiếu, cấu hình sai và quy trình xuất đúng một bảng. Đã đối chiếu riêng cấu hình gốc trên 12 ảnh thật: mặt nạ, vector và điểm so khớp của bốn đặc trưng trùng chương trình demo.
