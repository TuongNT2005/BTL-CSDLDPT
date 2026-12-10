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
├── Báo cáo/                   # Báo cáo môn học, đề bài và tài liệu mẫu tham khảo
│   ├── Bao_cao_1_Lop1_Nhom26.docx
│   ├── Bao_cao_2_Lop1_Nhom26.docx
│   ├── Bao_cao_2_Lop1_Nhom26.pdf
│   ├── [D23-Lớp 1]_Nhóm _26_Lần_1.pdf
│   ├── [D22 lớp 4] Nhóm 13.pdf
│   └── Đề bài.docx
├── cbir_experiment/           # Thực nghiệm chấm điểm cấu hình và chọn K phân cụm
├── code/
│   ├── config.json            # File duy nhất để chỉnh tham số đặc trưng, cụm và trọng số
│   ├── cbir_config.py         # Đọc, kiểm tra cấu hình và tính số chiều vector
│   ├── preprocessor.py        # FloodFill tách nền, Bounding Box và phân vùng theo cấu hình
│   ├── feature_extractor.py   # GCH, RCH, TP, LBP nhận tham số từ config.json
│   ├── tp_clustering.py       # Phân cụm K-Medoids trên TP và chọn cụm ứng viên
│   ├── database.py            # SQLite: một bảng images chứa thông tin ảnh, bốn BLOB, mã cụm và cờ đại diện
│   ├── search_engine.py       # Engine tìm kiếm tương đồng ma trận NumPy, kết hợp trọng số, Top-K
│   ├── build_database.py      # Nạp cấu hình, trích đặc trưng, phân cụm và lưu vào SQLite
│   ├── test_query.py          # Script kiểm thử truy vấn hình ảnh từ dòng lệnh (CLI)
│   ├── evaluate_system.py     # Đánh giá luồng hiện tại bằng điểm tham chiếu: nDCG@5, P@5/10/20, thời gian
│   ├── tests/                 # Bộ kiểm thử đơn vị cho DB, cập nhật thủ công và phân cụm TP
│   ├── wine_database.db       # File CSDL SQLite chứa toàn bộ 735 ảnh và vector đặc trưng
│   ├── README.md              # Tài liệu kỹ thuật quy trình cập nhật và lưu trữ CSDL
│   └── app.py                 # Giao diện Web tương tác trực quan (Streamlit)
├── docs/                      # Ghi chú kỹ thuật, giải thích mã nguồn và tài liệu tham khảo
│   ├── dpt 2-2011.pdf
│   ├── explain-code.md
│   ├── note.md
│   └── notes.docx
├── query_dataset_100/         # Bộ 100 ảnh truy vấn nguồn & hồ sơ kiểm tra trùng (audit)
├── wine_images/               # Kho 735 ảnh chai rượu (Champagne, Port, Sherry, Spark, White wine)
├── cap_nhat_du_lieu.bat       # Chủ động tính lại toàn bộ đặc trưng và cụm TP
├── run_app.bat                # Khởi chạy ứng dụng Demo Web Streamlit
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
Mở `code/config.json`, chỉnh số bin GCH/RCH, số vùng RCH, số lát TP, vùng LBP, trọng số hoặc top-k rồi lưu. Sau khi sửa ảnh hoặc cấu hình, chạy `python code/build_database.py` ở thư mục gốc và đợi hoàn tất rồi mới mở demo. Chương trình luôn tính lại toàn bộ đặc trưng và cụm TP. Demo không tự cập nhật dữ liệu. File `cap_nhat_du_lieu.bat` vẫn gọi được cùng chương trình này.

### Bước 3: Thử nghiệm truy vấn bằng dòng lệnh (CLI)
```bash
cd code
python test_query.py --image "../wine_images/Champagne/champ_agr2.jpg" --top_k 5
```

### Bước 4: Khởi chạy Giao diện Web Demo trực quan (Streamlit)

**Cách 1 (Đơn giản nhất):**  
Click đúp chuột vào file `run_app.bat` ở thư mục gốc dự án.

**Cách 2 (Dùng lệnh terminal):**  
```bash
cd code
python -m streamlit run app.py
```
*(Lưu ý dùng cú pháp `python -m streamlit ...` để tránh lỗi biến môi trường PATH trên Windows).*  
Giao diện sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

---

## 3. Các chức năng nổi bật trên Giao diện Web Demo
- **Tìm kiếm đa dạng:** Cho phép tải ảnh từ máy tính hoặc chọn tên tệp trong kho 735 ảnh mẫu.
- **Minh họa kết quả trung gian minh bạch:**
  + Hiển thị Bounding Box, kích thước thực ($W_b, H_b$) và mặt nạ nhị phân tách đối tượng.
  + Vẽ trực quan GCH, RCH, TP và LBP theo đúng số chiều và phân vùng của cấu hình hiện tại.
- **Tinh chỉnh trọng số trực tiếp (Dynamic Weights):** Cho phép người dùng kéo slider thay đổi trọng số của từng đặc trưng (Màu sắc, Dáng chai, Hoa văn nhãn) để trực tiếp quan sát sự thay đổi trong kết quả xếp hạng.
- **Top 5 ảnh tương đồng nhất:** Hiển thị tên ảnh, thứ hạng, điểm tương đồng và điểm chi tiết từng đặc trưng.
- **Thời gian truy vấn:** Giao diện hiển thị thời gian đo thực tế cho mỗi truy vấn.

Demo đọc cấu hình từ `code/config.json`. Mỗi lần thay đổi ảnh hoặc cấu hình, chạy
`python code/build_database.py` rồi mở demo hoặc bấm **Nạp lại dữ liệu đã cập nhật**.
Ứng dụng chỉ đọc dữ liệu đã dựng; chương trình Python thực hiện việc cập nhật.
Xem `code/README.md` để biết quy trình cập nhật, cấu trúc CSDL và kiểm thử.
Bảng so sánh cấu hình vẫn nằm riêng trong `cbir_experiment/output/summary.csv`.
