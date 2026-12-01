# Demo đang dùng cấu hình C03451

| Thành phần | Thiết lập |
|---|---|
| GCH | HSV 8×4×4, 128 chiều; trọng số 0 |
| RCH | 4 vùng, HSV 8×4×4 mỗi vùng, 512 chiều; trọng số 0,1 |
| TP | 64 lát, 64 chiều; trọng số 0,7 |
| LBP | Nửa dưới chai, 256 chiều; trọng số 0,2 |

Các giá trị dùng chung nằm trong `cbir_config.py`. CSDL đã được trích xuất lại cho đủ 735 ảnh.

Khởi động lại demo để nạp cấu hình, vector và giá trị thanh trượt mới:

```powershell
cd D:\project\BTL-CSDLDPT\code
python -m streamlit run app.py
```

Hoặc chạy `run_app.bat` ở thư mục gốc dự án.

Truy vấn từ dòng lệnh:

```powershell
python test_query.py --image "../wine_images/Champagne/champ_agr2.jpg"
```

Nếu thay tham số trích xuất, chạy `python build_database.py` trước khi mở demo. Chỉ thay trọng số thì dùng lại được vector hiện tại. Chương trình dựng CSDL trong tệp tạm, kiểm tra đầy đủ rồi mới thay bản đang dùng. CSDL lưu mô tả cấu hình để phát hiện vector cũ, kể cả trường hợp đổi vùng LBP mà vẫn giữ 256 chiều.

Tab đánh giá đọc dòng C03451 từ `../cbir_experiment/output/summary.csv`. Các chỉ số trong bảng được tính trên cùng 100 truy vấn với điểm tham chiếu AI tạm thời; không phải độ chính xác đã được người thật xác nhận. Kéo thanh trượt thay đổi truy vấn hiện tại, không tính lại bảng thực nghiệm đã lưu.

`evaluate_system.py` là script cũ đo tính nhất quán theo danh mục/nhóm tự quy đổi; các chỉ số đó không thay thế đánh giá CBIR bằng điểm tham chiếu. Dùng `cbir_experiment` để so sánh cấu hình theo bộ điểm đã thống nhất.

Mã và CSDL trước khi áp dụng được sao lưu tại `../.history/before_C03451/code/`.
Để quay lại, đóng demo rồi sao chép các tệp từ thư mục sao lưu về `code/`. Trích xuất, so khớp, giao diện và CSDL phải được khôi phục cùng nhau.

Kiểm tra cấu hình và bảo vệ CSDL cũ:

```powershell
python -B -X utf8 -m unittest discover -s tests -v
```
