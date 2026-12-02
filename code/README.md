# Cập nhật dữ liệu bằng Python

Sau khi sửa ảnh hoặc tham số trong `code/config.json`, chạy
`python code/build_database.py` ở thư mục gốc dự án. Đợi hoàn tất rồi mở
demo bằng `run_app.bat`. Nếu demo đang mở, bấm **Nạp lại dữ liệu đã cập nhật**.

Mỗi lần chạy đều trích xuất lại GCH, RCH, TP, LBP cho toàn bộ kho ảnh.
Nếu bật phân cụm trong cấu hình, chương trình cũng phân cụm TP lại từ đầu,
ghi `cluster_id` và đánh dấu ảnh đại diện bằng `is_medoid` trong SQLite. Không dùng lại vector hoặc kết quả
phân cụm của lần trước, kể cả khi chỉ đổi trọng số.

Ứng dụng, công cụ truy vấn và lệnh đánh giá chỉ đọc dữ liệu đã được dựng.
Người dùng chủ động chạy chương trình Python sau khi sửa cấu hình hoặc thêm, xóa, sửa ảnh.
Mọi tham số được lấy từ `config.json` khi chạy, không lưu bản cấu hình
cũ hoặc mã cập nhật trong CSDL để đối chiếu.

## Cách chạy

Chạy từ thư mục gốc:

```powershell
python code/build_database.py
```

Hoặc nhấp đúp `cap_nhat_du_lieu.bat`. File BAT gọi cùng chương trình Python:

```powershell
.\cap_nhat_du_lieu.bat
```

Chạy không dừng ở màn hình chờ khi kiểm tra bằng dòng lệnh:

```powershell
.\cap_nhat_du_lieu.bat --no-pause
```

Chương trình thực hiện bốn bước: nạp cấu hình, trích đặc trưng, phân cụm TP
và lưu lại vào SQLite. Các vector cùng thông tin ảnh được giữ trong RAM
đến khi phân cụm xong, sau đó ghi lại toàn bộ bảng `images`. Không tính hash,
không tạo CSDL tạm hoặc đọc lại toàn bộ vector để kiểm tra sau khi ghi.

## File cấu hình

`config.json` chứa tham số tiền xử lý, bốn đặc trưng, trọng số, số kết quả
và cấu hình phân cụm. Các tham số được truyền cùng nhau cho ảnh kho và ảnh
truy vấn. Cấu hình hiện tại là C07231:

| Thành phần | Giá trị |
|---|---|
| Tách nền | Ngưỡng trắng 240, phép đóng 7 nhân 7 |
| GCH | HSV 12/4/4, 192 chiều |
| RCH | HSV 8/4/4, 3 vùng, 384 chiều |
| TP | 64 lát |
| LBP | Hai phần ba phía dưới, 256 chiều |
| Trọng số GCH/RCH/TP/LBP | 0,1 / 0,1 / 0,4 / 0,4 |
| Phân cụm | K-Medoids tự viết, K=19, khởi tạo một lần với seed=0, tối đa 100 vòng |
| Ứng viên | Lấy lần lượt các cụm gần nhất đến đủ ít nhất 100 ảnh hợp lệ |
| Kết quả mặc định | 5 ảnh |

Khi chỉ thay trọng số trên giao diện, chương trình tính lại điểm kết hợp
cho truy vấn hiện tại. Các thao tác thử trực tiếp này không ghi cấu hình
hoặc cập nhật dữ liệu trên đĩa.

## Lưu trữ dữ liệu

Ảnh gốc nằm trong `wine_images`. SQLite chỉ có một bảng `images`, chứa
thông tin ảnh, bốn vector BLOB float32, `cluster_id` và `is_medoid`.
`is_medoid=1` đánh dấu ảnh đại diện của cụm; các ảnh còn lại có giá trị 0.
TP đại diện chính là `tp_blob` của ảnh đó, không lưu thêm bản sao.

`idx_images_cluster` giúp đọc các ảnh thuộc cụm được chọn. Chỉ mục duy nhất
`idx_images_medoid` chỉ chứa các dòng `is_medoid=1`, giúp đọc đại diện và
không cho hai ảnh cùng cụm được đánh dấu đại diện. Không có tệp đại diện
riêng hoặc bảng cấu hình. Chương trình Python ghi lại SQLite theo cấu hình hiện tại.

Khi khởi động, ứng dụng nạp danh sách ảnh, mã cụm và TP của các đại diện.
Khi truy vấn, ứng dụng chỉ đọc bốn vector của ảnh trong các cụm được chọn.
Chỉ mục SQL lọc theo mã cụm, không tự tính khoảng cách giữa các vector.

## Thực nghiệm chọn K

```powershell
python -X utf8 cbir_experiment/find_k.py
python -X utf8 cbir_experiment/find_k.py --apply
```

Chương trình chỉ đọc TP đã cập nhật trong DB. K thử nằm trong mảng
`K_VALUES`, mặc định từ 2 đến 100, bước 1. Kết quả giữ trong RAM và in bốn
cột: K, chi phí ước tính, chi phí thực, chi phí giảm. Không xuất Excel/CSV,
không dùng điểm chấm hoặc tiêu chí giữ top 5 để chọn K.

`--apply` chỉ ghi K và tham số phân cụm vào `config.json`. Sau đó phải chạy
`python code/build_database.py` để dựng lại dữ liệu trước khi dùng demo. Chương trình
chọn K không tự dựng CSDL hoặc chỉ mục cho ứng dụng.

## Đọc mã nguồn

1. `cbir_config.py`: đọc và kiểm tra tham số.
2. `build_database.py`: nạp cấu hình, trích đặc trưng, phân cụm và lưu vào CSDL.
3. `preprocessor.py` và `feature_extractor.py`: xử lý ảnh và trích xuất.
4. `tp_clustering.py`: phép đo TP, K-Medoids, lưu và đọc đại diện.
5. `database.py`: một bảng SQLite, đọc/ghi vector và mã cụm.
6. `search_engine.py`: chỉ đọc dữ liệu, chọn cụm và xếp hạng.
7. `app.py`: giao diện; nút nạp lại chỉ đọc kết quả đã cập nhật.

## Đánh giá và kiểm thử

Trong thư mục `code`, chạy:

```powershell
python -X utf8 evaluate_system.py
python -B -X utf8 -m unittest discover -s tests -v
```

Đánh giá dùng 100 truy vấn và `grades.csv` hiện có, không dùng loại rượu
làm đáp án. Bảng điểm là tham chiếu AI tạm thời. Bảng
`cbir_experiment/output/summary.csv` vẫn thuộc thực nghiệm cấu hình quét
toàn bộ trước đây; không tự thay đổi sau khi dựng lại CSDL.
