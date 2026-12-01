# BÀI TẬP LỚN: CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN
## ĐỀ TÀI: XÂY DỰNG HỆ CSDL LƯU TRỮ VÀ TÌM KIẾM ẢNH CHAI RƯỢU

**Giảng viên hướng dẫn:** TS. Nguyễn Đình Hóa  
**Nhóm học phần:** Nhóm 01 - **Nhóm thực hiện:** Nhóm 26  
**Thành viên nhóm:**
- Nguyễn Trung Tường - B23DCCN909
- Nguyễn Đình Khải - B23DCCN420
- Bùi Văn Đạt - B23DCCN126

---

## 1. Cấu trúc thư mục dự án

```
BTL-CSDLDPT/
├── Báo cáo/
│   ├── BAO_CAO_HOAN_CHINH_CSDLDPT_NHOM26.md   <-- Báo cáo hoàn chỉnh từ Phần 1 đến Phần 5 dạng Markdown
│   ├── Bao_cao_1_Lop1_Nhom26.docx             <-- Báo cáo Phần 1 & 2 ban đầu của nhóm
│   └── [D23-Lớp 1]_Nhóm _26_Lần_1.pdf         <-- Bản nộp Phần 1 & 2
├── code/
│   ├── config.json            # File duy nhất để chỉnh tham số đặc trưng và trọng số
│   ├── cbir_config.py         # Đọc, kiểm tra cấu hình và tính số chiều vector
│   ├── database_sync.py       # Tự cập nhật đặc trưng/CSDL khi tham số hoặc ảnh thay đổi
│   ├── preprocessor.py        # FloodFill tách nền, Bounding Box và phân vùng theo cấu hình
│   ├── feature_extractor.py   # GCH, RCH, TP, LBP nhận tham số từ config.json
│   ├── database.py            # Quản trị CSDL SQLite (bảng categories, images, features dạng BLOB)
│   ├── search_engine.py       # Engine tìm kiếm tương đồng ma trận NumPy, kết hợp trọng số, Top-K
│   ├── build_database.py      # Script tự động trích xuất 735 ảnh và nạp vào wine_database.db
│   ├── test_query.py          # Script kiểm thử truy vấn hình ảnh từ dòng lệnh (CLI)
│   ├── evaluate_system.py     # Script đánh giá thực nghiệm (P@1, P@3, P@5, Latency)
│   ├── wine_database.db       # File CSDL SQLite chứa toàn bộ 735 ảnh và vector đặc trưng
│   └── app.py                 # Giao diện Web tương tác trực quan (Streamlit)
├── wine_images/               # Kho 735 ảnh chai rượu (Champagne, Port, Sherry, Spark, White wine)
└── README.md                  # Hướng dẫn cài đặt và sử dụng
```

---

## 2. Hướng dẫn cài đặt & Khởi chạy

### Bước 1: Cài đặt các thư viện cần thiết
Nếu máy tính chưa có các thư viện xử lý ảnh và giao diện, hãy mở Terminal/PowerShell và chạy:
```bash
pip install opencv-python numpy scikit-image streamlit pillow matplotlib
```

### Bước 2: Chỉnh cấu hình nếu cần
Mở `code/config.json`, chỉnh số bin GCH/RCH, số vùng RCH, số lát TP, vùng LBP, trọng số hoặc top-k rồi lưu. Khi chạy demo hay lệnh truy vấn ở bước dưới, chương trình tự kiểm tra và cập nhật CSDL. Chỉ đổi trọng số thì dùng lại vector đã có.

### Bước 3: Thử nghiệm truy vấn bằng dòng lệnh (CLI)
```bash
cd code
python test_query.py --image "../wine_images/Champagne/champ_agr2.jpg" --top_k 5
```

### Bước 4: Khởi chạy Giao diện Web Demo trực quan (Streamlit)

**Cách 1 (Đơn giản nhất):**  
Click đúp chuột vào file `run_app.bat` ở thư mục gốc dự án hoặc thư mục `code/`.

**Cách 2 (Dùng lệnh terminal):**  
```bash
cd code
python -m streamlit run app.py
```
*(Lưu ý dùng cú pháp `python -m streamlit ...` để tránh lỗi biến môi trường PATH trên Windows).*  
Giao diện sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

---

## 3. Các chức năng nổi bật trên Giao diện Web Demo
- **Tìm kiếm đa dạng:** Cho phép tải ảnh từ máy tính (Upload) hoặc chọn nhanh từ kho 735 ảnh mẫu theo danh mục.
- **Minh họa kết quả trung gian minh bạch:**
  + Hiển thị Bounding Box, kích thước thực ($W_b, H_b$) và mặt nạ nhị phân tách đối tượng.
  + Vẽ trực quan GCH, RCH, TP và LBP theo đúng số chiều và phân vùng của cấu hình hiện tại.
- **Tinh chỉnh trọng số trực tiếp (Dynamic Weights):** Cho phép người dùng kéo slider thay đổi trọng số của từng đặc trưng (Màu sắc, Dáng chai, Hoa văn nhãn) để trực tiếp quan sát sự thay đổi trong kết quả xếp hạng.
- **Top 5 ảnh tương đồng nhất:** Hiển thị thứ hạng kèm % tương đồng, phân loại dòng rượu và điểm chi tiết từng đặc trưng.
- **Thời gian truy vấn:** Giao diện hiển thị thời gian đo thực tế cho mỗi truy vấn.

Demo dùng `code/config.json`, mặc định C07231 với cả bốn trọng số dương. Khi đổi tham số trích xuất, chương trình tự dựng lại đặc trưng của 735 ảnh. Nếu giao diện đang mở, bấm **Nạp lại cấu hình và CSDL**. Xem `code/README.md` để đọc luồng mã, các trường cấu hình và cách kiểm thử. Kết quả so sánh cấu hình vẫn nằm riêng trong `cbir_experiment/output/summary.csv`, theo bộ điểm tham chiếu AI đã thống nhất.
