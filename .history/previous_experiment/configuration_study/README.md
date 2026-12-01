# Chương trình tìm cấu hình cho Wine CBIR

Chương trình thực nghiệm chạy độc lập trong `configuration_study/`. Chương trình không sửa mã trong `code/`, không kết nối và không ghi `wine_database.db`. Kết quả được xuất thành cấu hình JSON để nhóm xem xét trước khi áp dụng vào demo.

## Trạng thái sau lần chấm AI ngày 29/11/2026

`data/relevance.csv` đã có đủ 73.440 điểm theo yêu cầu tự chấm của người dùng. Có **192 cặp được trợ lý AI xem trực tiếp**, 73.248 cặp còn lại là **điểm ước lượng bằng mô hình**, không phải đã xem từng cặp. CSV ghi `assessor_type` và `review_status` để phân biệt.

Mô hình tham chiếu là DINOv2-S, dùng CLS cosine; không dùng điểm GCH/RCH/TP/LBP của chương trình đang tối ưu. Ba ngưỡng chuyển cosine thành điểm 0–3 được hiệu chỉnh bằng 192 nhận xét trực quan thuộc 12 truy vấn **dev**. Điểm test không được dùng để hiệu chỉnh ngưỡng. Kho và ảnh truy vấn được xử lý tại máy; không gửi ảnh lên dịch vụ ngoài.

Khi bỏ lần lượt từng truy vấn hiệu chỉnh ra để kiểm tra, mức trùng điểm chính xác là **63,0%**, lệch tối đa một mức là **97,9%** trên các cặp đã xem. Đây là kiểm tra so với một người chấm AI, không phải so với người thật. Nó cho thấy nhãn ước lượng còn nhiễu đáng kể, đặc biệt ở ranh giới 1–2. Kết quả tìm cấu hình hiện là kết quả tạm theo bộ tham chiếu AI; không được trình bày như đã được con người xác nhận.

Dấu vết: `data/ai_grading/calibration.csv`, `grading_report.json`, `model_provenance.json` và bảng ảnh trong `review_evidence.zip`. Embedding nằm trong cache để tái lập, không đưa vào gói mã nguồn. Lệnh `embed` tải mô hình khi cần.

Đã tìm cấu hình trong lưới và lưu `results/best_config.json`. Kết quả test hiện có ở `results/test_selected/` và `results/test_baseline/`; bản đọc nhanh là `results/summary_vi.txt`. Với nhãn AI, nDCG@5 chung tăng từ 0,7190 lên 0,7633; riêng 12 truy vấn ngoài kho giảm từ 0,7546 xuống 0,7305. Chưa áp dụng các tham số này vào demo cũ.

Tái tạo điểm AI với đúng phiên bản mô hình đã cố định:

```powershell
python -m pip install -r requirements-ai.txt
python tools/ai_reference.py embed
python tools/ai_reference.py grade
python run.py validate-labels
```

Lệnh `grade` dùng lại điểm trực quan trong `calibration.csv`, ghi lại `relevance.csv`. Các mốc cosine không phải các mức cảm nhận phổ quát; không dùng nguyên ngưỡng này cho bộ ảnh khác mà chưa kiểm chứng. Nguồn mô hình: [DINOv2 của Meta](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md), [bản ONNX được cố định phiên bản](https://huggingface.co/Xenova/dinov2-small/tree/c2bb04a51fab207c420665f1946016107bffc701).

## 1. Chương trình tối ưu cái gì?

Điểm của một ứng viên được tính bằng tổng có trọng số của bốn độ tương đồng:

`score = w_gch × sim_gch + w_rch × sim_rch + w_tp × sim_tp + w_lbp × sim_lbp`

Các độ tương đồng giữ đúng công thức trong demo: histogram intersection cho GCH/LBP, trung bình intersection từng vùng cho RCH, tổng min chia tổng max cho TP. Đặc trưng histogram chuẩn hóa tổng 1; mỗi vùng RCH chuẩn hóa riêng. Không dùng tên loại rượu làm nhãn tương đồng.

Phạm vi mặc định trong `configs/search_space.json`:

| Đặc trưng | Tham số thử | Số lựa chọn |
|---|---|---:|
| GCH | HSV: `[8,4,4]`, `[12,4,4]`, `[16,4,4]` | 3 |
| RCH | 2, 3 hoặc 4 dải ngang, HSV `[8,4,4]` | 3 |
| TP | 64, 128 hoặc 256 lát | 3 |
| LBP | nửa dưới hoặc hai phần ba dưới của chai | 2 |
| Trọng số | Không âm, tổng 1, bước 0.1 | 286 bộ |

Có 54 tổ hợp đặc trưng × 286 bộ trọng số = **15.444 tổ hợp trong lưới**. Chương trình còn thử cấu hình gốc, trọng số bằng nhau và từng đặc trưng riêng. Tham số HSV của RCH có thể thay đổi độc lập với GCH trong JSON. Tiền xử lý và quy tắc LBP cơ bản được giữ cố định để giới hạn phạm vi thí nghiệm; LBP dùng 8 láng giềng, bán kính 1, histogram 256 bin.

Chế độ `joint` mặc định thử đầy đủ lưới đã khai báo. “Tối ưu” chỉ có nghĩa là tốt nhất trên tập phát triển trong những ứng viên đã thử; không phải tối ưu cho mọi ảnh hoặc mọi giá trị tham số liên tục. Bước trọng số 0.05 sẽ tạo 1.771 bộ, nên chi phí tăng đáng kể.

Chế độ `coordinate` sàng lọc từng đặc trưng, giữ tối đa hai lựa chọn rồi luân phiên thay một đặc trưng và thử lại trọng số. Chế độ này nhanh hơn nhưng có thể bỏ sót tương tác giữa nhiều đặc trưng. `trials.csv` ghi rõ các cấu hình đã thực sự chạy.

## 2. Dữ liệu và điểm tham chiếu

Đầu vào mặc định:

- Kho ảnh: `../wine_images/`.
- Danh mục 100 truy vấn: `../query_dataset_100/queries.csv`, gồm 60 ảnh nội bộ và 40 ảnh ngoài.
- Ảnh phải có kích thước 480×640. Nếu không tạo được mặt nạ chai hợp lệ, chương trình báo rõ ảnh cần kiểm tra.

Lệnh `prepare` khử bản sao byte/pixel trong kho và tạo mã ảnh ổn định theo SHA-256 pixel. Các bản root và bản trong thư mục con của cùng ảnh được tính là một ứng viên. Truy vấn nội bộ loại đúng ảnh nguồn; truy vấn ngoài phải không trùng byte/pixel với kho. Kiểm tra này không thay thế việc xem xét ảnh gần trùng do đổi crop, màu hay góc chụp.

Chia cố định seed `20261129`, theo nguồn ảnh:

| Tập | Ảnh nội bộ | Ảnh ngoài | Tổng truy vấn | Cặp cần chấm |
|---|---:|---:|---:|---:|
| Phát triển (`dev`) | 42 | 28 | 70 | 51.408 |
| Kiểm tra (`test`) | 18 | 12 | 30 | 22.032 |
| Tổng | 60 | 40 | 100 | 73.440 |

Tập test gồm các truy vấn riêng; kho 735 ứng viên được dùng chung cho cả hai tập. Đây là chia truy vấn để đánh giá truy xuất trên một kho cố định. Nếu muốn đo khả năng tổng quát sang sản phẩm/nhãn chai hoàn toàn mới, cần một thiết kế chia khác.

Nếu nhiều truy vấn là biến thể của cùng một ảnh/sản phẩm, bổ sung `group_id` vào danh mục nguồn **trước** `prepare` để chúng cùng một tập. Mặc định chỉ gộp các truy vấn có cùng pixel hash. Không tự gộp theo loại rượu.

Nếu chấm lại bằng người thật, điền `data/qrels_template.csv`, lưu bản đã chấm thành `data/relevance.csv` hoặc dùng `--labels` để giữ hai bộ riêng:

```csv
query_id,candidate_id,grade,assessor_type,note
Q001,Gxxxxxxxxxxxxxxxxxxxx,3,human,Tuong dong cao
Q001,Gyyyyyyyyyyyyyyyyyyyy,0,human,Khong tuong dong
```

Mã ở ví dụ chỉ minh họa; phải dùng mã có thật trong template. Tra đường dẫn ảnh ở `data/queries.csv` và `data/gallery.csv`. `path` tính từ gốc dự án.

Quy ước chung để chấm tương đồng ngoại hình tổng thể:

| Điểm | Ý nghĩa |
|---:|---|
| 0 | Không hoặc rất ít tương đồng tổng thể |
| 1 | Có một vài nét giống, tương đồng tổng thể thấp |
| 2 | Tương đồng rõ, phù hợp làm kết quả truy xuất |
| 3 | Rất tương đồng tổng thể |

Quan sát đồng thời màu, bố trí màu/nhãn, dáng chai và hoa văn/kết cấu. Đây là một điểm tổng thể, không phải đếm số đặc trưng giống nhau. Thống nhất ví dụ chuẩn trước khi chấm hàng loạt. Nên chấm ẩn tên thuật toán, điểm máy và thứ hạng.

`assessor_type` và `note` là cột ghi nguồn và giải thích; không tham gia công thức tính. Ghi đúng nguồn thực tế (`human`, `ai_assisted_reviewed`, ...). Hai người chấm cần thống nhất thành một điểm/cặp trước khi nạp; chương trình từ chối cặp lặp.

**Ô trống là chưa chấm, không phải điểm 0.** Với cách đánh giá toàn kho đã thống nhất, mỗi truy vấn của tập đang chạy phải có điểm cho mọi ứng viên hợp lệ. Có thể hoàn thành 51.408 điểm dev trước để tìm cấu hình; điểm test chưa cần trong bước này. Không dùng độ tương đồng của chính thuật toán để sinh đáp án tham chiếu.

## 3. Cách chạy trên PowerShell

Python 3.10+; thư viện trong `requirements.txt`. Môi trường hiện tại đã có NumPy, OpenCV và Pillow.

```powershell
Set-Location 'D:\project\BTL-CSDLDPT\configuration_study'
python -m pip install -r requirements.txt
python run.py prepare
python run.py status
python run.py parity --samples 12
python run.py precompute
```

`prepare` không ghi đè template đã tồn tại và không sửa điểm người chấm. Nếu dữ liệu hoặc cách chia thay đổi, dùng `--study-dir` mới để giữ khả năng đối chiếu thí nghiệm. Mọi lệnh hỗ trợ `--project-root` và `--study-dir`; xem `python run.py <lenh> --help`.

Sau khi điền điểm tham chiếu, chạy:

```powershell
python run.py validate-labels --split dev
python run.py tune
```

Hoặc chạy sàng lọc nhanh:

```powershell
python run.py tune --search-mode coordinate --output-dir results/coordinate
```

Sau khi chọn xong và cố định `results/best_config.json`, hoàn thiện điểm test rồi chạy:

```powershell
python run.py validate-labels --split test
python run.py evaluate
```

Đánh giá cấu hình gốc trên cùng test để có đối chứng:

```powershell
python run.py evaluate --profile configs/baseline.json
```

Hai lần đánh giá được lưu ở hai thư mục theo fingerprint cấu hình. Chỉ so sánh khi dùng cùng phiên bản kho, test và điểm tham chiếu. Không dùng kết quả test để tiếp tục sửa tham số rồi vẫn gọi đó là đánh giá độc lập.

Trong lần chạy đã bàn giao, dùng `--output-dir results/test_selected` và `--output-dir results/test_baseline` để đặt tên thư mục dễ đọc.

## 4. Chỉ số và quy tắc lựa chọn

- Chính: trung bình **nDCG@5** trên các truy vấn dev. Gain = `2^grade - 1`; discount ở hạng r = `1/log2(r+1)`. IDCG lấy năm điểm tham chiếu cao nhất **trong toàn bộ ứng viên hợp lệ**, không phải chỉ năm ảnh được trả về.
- Phụ: **P@5, P@10, P@20**, xem điểm từ 2 trở lên là phù hợp. Mẫu số cố định bằng k. Một truy vấn chỉ có hai ảnh phù hợp thì P@5 tối đa 0.4; báo cáo có số này để đọc đúng kết quả.
- Nếu IDCG=0, nDCG của truy vấn bằng 0 và báo cáo số truy vấn đó. Nếu toàn bộ dev có IDCG=0, từ chối chọn cấu hình vì không có tín hiệu để so sánh.
- Mỗi truy vấn có trọng số bằng nhau khi tính trung bình. Báo cáo còn tách theo nguồn `internal`/`external`.
- Loại ảnh tự khớp trước khi xếp hạng. Điểm bằng nhau được phân xử theo `candidate_id` tăng dần, ổn định giữa các lần chạy.
- Phân xử khi các cấu hình có chỉ số bằng nhau: nDCG@5 → P@5 → P@10 → P@20 → ít chiều đặc trưng đang sử dụng hơn → ít đặc trưng hơn → ứng viên được thử trước. Không chọn theo thời gian chạy nhiễu của một lần đo.

Việc tính IDCG trên toàn kho xử lý được trường hợp một truy vấn có rất nhiều ảnh tương đồng: không buộc một tập top 5 duy nhất. Nhiều thứ tự có cùng điểm tham chiếu có thể đạt chất lượng bằng nhau.

## 5. Tệp kết quả

| Tệp | Nội dung |
|---|---|
| `data/study_manifest.json` | Phiên bản kho, query, SHA-256, ảnh bị loại và chia tập |
| `data/qrels_template.csv` | Các cặp cần chấm; grade để trống |
| `results/parity.json` | Kiểm tra vector/điểm với chương trình gốc |
| `results/precompute.json` | Thống kê cache và thời gian trích xuất thực tế |
| `results/trials.csv` | Mọi cấu hình đã thử, trọng số và các chỉ số dev |
| `results/best_config.json` | Cấu hình được chọn và dấu vết thí nghiệm |
| `results/baseline_comparison_dev.csv` | Đối chiếu gốc, trọng số bằng nhau và cấu hình chọn |
| `results/per_query_dev.csv` | Chỉ số từng truy vấn dev |
| `results/top20_dev.csv` | Thứ hạng, điểm thuật toán và điểm tham chiếu |
| `results/evaluation_test_*/` | Báo cáo test và bản cấu hình đã đánh giá |

Cache chỉ chứa mảng số/chuỗi NPZ, nạp bằng `allow_pickle=False`. Khóa cache chứa SHA ảnh, tham số, mã trích xuất và phiên bản NumPy/OpenCV. Ảnh nội bộ trùng byte với kho dùng lại vector. Lệnh nạp dữ liệu kiểm tra lại SHA trước khi sử dụng; ảnh đổi thì từ chối tiếp tục trên manifest cũ. Nếu cache hỏng, chương trình nêu tệp cần xóa để tính lại.

`precompute` không cần điểm và không tạo “cấu hình tốt nhất”. `tune` từ chối xuất kết quả khi điểm dev thiếu. Không có cấu hình tốt nhất hợp lệ trước khi hoàn thành chấm.

## 6. Kiểm thử và áp dụng vào demo

```powershell
python -X utf8 -m unittest discover -s tests -v
```

Kiểm thử bao gồm công thức nDCG, IDCG toàn kho, loại tự khớp, thứ tự khi hòa điểm, kiểm soát dữ liệu thiếu, chia nhóm, tách dev/test, cache và quy trình tìm cấu hình → đánh giá test. Nhãn tổng hợp chỉ tồn tại trong thư mục tạm của kiểm thử; không dùng để chấm bộ 100 truy vấn thật.

`parity` chỉ gọi hàm trích xuất và các hàm tĩnh tính tương đồng của mã cũ. Không khởi tạo lớp CSDL. Nó so sánh mặt nạ, bounding box, vector bốn đặc trưng và điểm tổng trong sai số 2e-6. Thứ tự các ảnh hòa điểm của demo cũ có thể khác do cách sắp xếp cũ.

Demo hiện tại đang viết cứng nhiều kích thước vector. Vì vậy nếu chỉ đổi trọng số, có thể giữ vector/CSDL cũ. Nếu kết quả chọn thay số bin, số vùng, số lát hoặc ROI LBP, cần cập nhật phần đọc cấu hình trong demo **và trích xuất lại vector của cả kho lẫn truy vấn**. Không thể chỉ thay bốn trọng số mà áp dụng được một bộ tham số đặc trưng mới. Công việc tích hợp này thực hiện sau khi có kết quả chọn đáng tin cậy; chương trình thực nghiệm hiện không tự sửa demo.
