# Chỉ sửa config.json rồi chạy chương trình

Tất cả tham số dùng trong demo nằm tại **`code/config.json`**. Bạn không phải sửa file Python hoặc tự dựng CSDL sau mỗi lần đổi tham số.

## Cách dùng

1. Mở `config.json`, sửa giá trị cần thử, lưu lại.
2. Chạy `run_app.bat` ở thư mục gốc, hoặc:

```powershell
cd D:\project\BTL-CSDLDPT\code
python -m streamlit run app.py
```

Nếu giao diện đang mở, bấm **Nạp lại cấu hình và CSDL**. Mỗi lần giao diện rerun đều đọc lại JSON. Sau khi kiểm tra cấu hình và kho ảnh, chương trình tự trích xuất lại khi cần; các giá trị mặc định trên giao diện cũng được cập nhật.

Nếu dùng gói ZIP để chuyển sang máy khác, hãy lưu thư mục `code` cũ rồi thay bằng toàn bộ thư mục `code` mới; giữ kho `wine_images` ở thư mục cha của `code`.

Truy vấn bằng dòng lệnh cũng tự đồng bộ trước khi tìm kiếm:

```powershell
python test_query.py --image "../wine_images/Champagne/champ_agr2.jpg"
```

## File cấu hình

Ví dụ đang dùng là **C07231**, cấu hình đứng đầu bảng mới với bốn trọng số dương:

```json
{
  "name": "C07231",
  "preprocessing": {"white_threshold": 240, "close_kernel": 7},
  "features": {
    "gch": {"hsv_bins": [12, 4, 4]},
    "rch": {"hsv_bins": [8, 4, 4], "regions": 3},
    "tp": {"slices": 64},
    "lbp": {"lower_fraction": [2, 3]}
  },
  "weights": {"gch": 0.1, "rch": 0.1, "tp": 0.4, "lbp": 0.4},
  "search": {"top_k": 5}
}
```

| Trường | Ý nghĩa |
|---|---|
| name | Tên để nhận diện cấu hình; có thể tự đặt |
| white_threshold | Cả ba kênh BGR từ ngưỡng này trở lên được coi là trắng; 1–255 |
| close_kernel | Kích thước phép đóng mặt nạ, số lẻ từ 1–63 |
| gch.hsv_bins | Số bin H/S/V toàn chai; số chiều bằng tích ba số |
| rch.hsv_bins | Số bin H/S/V mỗi vùng, độc lập với GCH |
| rch.regions | Số dải ngang; số chiều RCH bằng tích số bin × số vùng |
| tp.slices | Số lát cắt chiều cao chai |
| lbp.lower_fraction | `[1,2]`: nửa dưới; `[2,3]`: hai phần ba dưới; `[1,1]`: toàn chai |
| weights | Cả bốn trọng số phải **lớn hơn 0**, tổng bằng 1 |
| top_k | Số kết quả mặc định, từ 1–20 |

LBP đang dùng quy tắc cơ bản: 8 láng giềng, bán kính 1, 256 bin. Tham số LBP được phép đổi trong file này là vùng lấy histogram.

Ví dụ: đổi `rch.regions` từ 3 sang 4 rồi chạy lại, chương trình nhận ra vector RCH đã thay đổi và tự dựng lại kho. Đổi `[2,3]` thành `[1,2]` cũng phải dựng lại, dù LBP vẫn có 256 chiều.

## Khi nào CSDL được cập nhật?

| Thay đổi | Xử lý tự động |
|---|---|
| Chưa có CSDL | Tạo mới và trích xuất toàn bộ ảnh |
| Đổi số bin, số vùng, số lát, vùng LBP, ngưỡng nền hoặc kernel | Trích xuất lại toàn bộ kho |
| Thêm, xóa, sửa nội dung ảnh | Cập nhật lại toàn bộ kho |
| Chỉ đổi trọng số, tên hoặc top_k | Dùng lại vector hiện có |
| Vector thiếu, sai kích thước hoặc không hữu hạn | Tự dựng lại |
| JSON không hợp lệ hoặc có ảnh lỗi khi dựng | Báo lỗi, giữ nguyên CSDL cũ |

Chương trình kiểm tra SHA-256 nội dung ảnh, không chỉ dựa vào thời gian sửa tệp. Nếu kho không đổi thì bước này chỉ đọc ảnh để kiểm tra; không trích xuất lại đặc trưng.

CSDL mới được dựng trong tệp tạm, kiểm tra số ảnh/vector và tính toàn vẹn rồi mới thay bản đang dùng. Giao diện luôn dùng vector query, vector kho và cách so khớp thuộc cùng một cấu hình.

## Đọc mã theo thứ tự này

1. **cbir_config.py**: `load_config()` đọc JSON; `validate_config()` kiểm tra; `feature_signature()` mô tả các tham số ảnh hưởng vector.
2. **database_sync.py**: `ensure_database()` kiểm tra DB và gọi dựng lại khi cần.
3. **build_database.py**: `scan_images()` nhận diện kho; `build_database()` trích xuất vào DB tạm và thay DB sau khi kiểm tra.
4. **search_engine.py**: khởi tạo bằng cấu hình, gọi tự đồng bộ rồi nạp vector và tìm kiếm.
5. **feature_extractor.py / preprocessor.py**: nhận `config` làm đối số, dùng cùng tham số cho ảnh kho và ảnh query.
6. **app.py**: đọc lại JSON mỗi lần chạy, quản lý cache theo cấu hình và phiên bản DB.

Tham số được truyền rõ ràng giữa các module, không lưu thành các hằng số đã đọc một lần rồi bị cũ khi sửa JSON.

## Bảng đánh giá trên giao diện

Tab đánh giá đọc `../cbir_experiment/output/summary.csv`. Nó chỉ hiển thị dòng có tên, toàn bộ tham số và trọng số khớp file cấu hình hiện tại. Nếu bạn tạo cấu hình chưa có trong bảng, giao diện sẽ thông báo chưa có kết quả đã lưu. Việc đồng bộ CSDL không tự chạy lại thí nghiệm so sánh cấu hình.

Bảng thực nghiệm hiện sử dụng điểm tham chiếu AI tạm thời. Thay trọng số trực tiếp trên giao diện chỉ thử truy vấn hiện tại và không ghi vào `config.json`.

## Kiểm thử và bản sao lưu

```powershell
python -B -X utf8 -m unittest discover -s tests -v
```

Kiểm thử dùng kho ảnh và DB tạm, bao gồm đổi trọng số không dựng lại, đổi từng đặc trưng tự dựng lại, thay ảnh, phát hiện vector cũ và giữ DB cũ khi lỗi. Không sửa cấu hình/ảnh thật khi chạy các kiểm thử này.

Bản mã và CSDL trước lần nâng cấp này nằm tại `../.history/before_auto_config/`. `build_database.py` vẫn có thể chạy riêng để buộc dựng lại, nhưng không cần dùng trong quy trình thường ngày.
