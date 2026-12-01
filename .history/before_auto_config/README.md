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
│   ├── cbir_config.py         # Cấu hình C03451: trọng số 0 / 0.1 / 0.7 / 0.2
│   ├── preprocessor.py        # FloodFill tách nền, Bounding Box, 4 dải ngang
│   ├── feature_extractor.py   # GCH (128d), RCH (512d), TP (64d), LBP nửa dưới (256d)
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

### Bước 2: Khởi tạo Cơ sở Dữ liệu (Đã có sẵn file `wine_database.db`)
Nếu muốn trích xuất lại toàn bộ 735 ảnh vào CSDL:
```bash
cd code
python build_database.py
```
*(Quá trình trích xuất toàn bộ 735 ảnh chỉ mất khoảng ~29 giây).*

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
  + Vẽ trực quan 4 đồ thị: GCH (128 bin), RCH (4 vùng, 512 bin), TP (64 lát) và LBP nửa dưới chai (256 bin).
- **Tinh chỉnh trọng số trực tiếp (Dynamic Weights):** Cho phép người dùng kéo slider thay đổi trọng số của từng đặc trưng (Màu sắc, Dáng chai, Hoa văn nhãn) để trực tiếp quan sát sự thay đổi trong kết quả xếp hạng.
- **Top 5 ảnh tương đồng nhất:** Hiển thị thứ hạng kèm % tương đồng, phân loại dòng rượu và điểm chi tiết từng đặc trưng.
- **Thời gian truy vấn:** Giao diện hiển thị thời gian đo thực tế cho mỗi truy vấn.

Demo đã áp dụng C03451 và dựng lại vector của 735 ảnh. Xem `code/README.md` để biết chi tiết cấu hình, cách kiểm tra và vị trí sao lưu bản cũ. Kết quả so sánh cấu hình nằm trong `cbir_experiment/output/summary.csv`, theo bộ điểm tham chiếu AI đã thống nhất.
