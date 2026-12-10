# CẨM NANG TOÀN TẬP: GIẢI THÍCH CHI TIẾT TỪNG DÒNG MÃ NGUỒN DỰ ÁN CBIR TÌM KIẾM ẢNH CHAI RƯỢU
**Dành cho người mới bắt đầu lập trình, sinh viên và nghiên cứu viên**  
**Hệ thống:** Tìm kiếm ảnh chai rượu tương đồng theo nội dung (Content-Based Image Retrieval - CBIR)  
**Môn học:** Cơ sở dữ liệu Đa phương tiện | Nhóm 26 - Lớp 01  
**Mục tiêu tài liệu:** Cung cấp tài liệu tra cứu và giải thích cặn kẽ từ lý thuyết, thuật ngữ chuyên ngành, thuật toán, từng dòng code, cho đến bảng tra cứu chi tiết toàn bộ các phương thức của OpenCV, NumPy, SQLite, Streamlit và Matplotlib được sử dụng trong dự án.

---

## MỤC LỤC
1. [Triết lý hệ thống: Máy tính "nhìn" và "so sánh" ảnh như thế nào?](#1-triết-lý-hệ-thống-máy-tính-nhìn-và-so-sánh-ảnh-như-thế-nào)
2. [Từ điển thuật ngữ & Khái niệm cốt lõi (Glossary)](#2-từ-điển-thuật-ngữ--khái-niệm-cốt-lõi-glossary)
   * 2.1. [CBIR là gì? So sánh với Text Search](#21-cbir-là-gì-so-sánh-với-text-search)
   * 2.2. [Độ đo Precision@K (P@1, P@3, P@5)](#22-độ-đo-precisionk-p1-p3-p5)
   * 2.3. [Hệ quản trị Cơ sở dữ liệu (DBMS) & SQLite](#23-hệ-quản-trị-cơ-sở-dữ-liệu-dbms--sqlite)
   * 2.4. [Vector đặc trưng (Feature Vector) & Không gian đặc trưng](#24-vector-đặc-trưng-feature-vector--không-gian-đặc-trưng)
   * 2.5. [Không gian màu RGB vs HSV](#25-không-gian-màu-rgb-vs-hsv)
   * 2.6. [Lượng tử hóa màu sắc (Color Quantization)](#26-lượng-tử-hóa-màu-sắc-color-quantization)
   * 2.7. [Độ đo tương đồng: Histogram Intersection & Jaccard/Ruzicka](#27-độ-đo-tương-đồng-histogram-intersection--jaccardruzicka)
   * 2.8. [Hình thái học toán học (Mathematical Morphology)](#28-hình-thái-học-toán-học-mathematical-morphology)
   * 2.9. [Thành phần liên thông (Connected Components)](#29-thành-phần-liên-thông-connected-components)
   * 2.10. [Nhóm tương đồng thị giác & Ma trận nhầm lẫn](#210-nhóm-tương-đồng-thị-giác--ma-trận-nhầm-lẫn)
3. [Bản đồ cấu trúc thư mục `code/` và vai trò từng file](#3-bản-đồ-cấu-trúc-thư-mục-code-và-vai-trò-từng-file)
4. [Phần 1: Tiền xử lý & Phân đoạn chai rượu (`preprocessor.py`)](#4-phần-1-tiền-xử-lý--phân-đoạn-chai-rượu-preprocessorpy)
5. [Phần 2: Trích xuất 4 bộ "Vân tay số" (`feature_extractor.py`)](#5-phần-2-trích-xuất-4-bộ-vân-tay-số-feature_extractorpy)
   * 5.1. [Lượng tử hóa màu HSV (`quantize_hsv`)](#51-lượng-tử-hóa-màu-hsv-quantize_hsv)
   * 5.2. [Đặc trưng 1: Màu sắc toàn cục GCH (128 chiều)](#52-đặc-trưng-1-màu-sắc-toàn-cục-gch-128-chiều)
   * 5.3. [Đặc trưng 2: Bố cục màu 3 vùng RCH (384 chiều)](#53-đặc-trưng-2-bố-cục-màu-3-vùng-rch-384-chiều)
   * 5.4. [Đặc trưng 3: Biên dạng dáng chai TP (128 chiều)](#54-đặc-trưng-3-biên-dạng-dáng-chai-tp-128-chiều)
   * 5.5. [Đặc trưng 4: Kết cấu hoa văn nhãn LBP (256 chiều)](#55-đặc-trưng-4-kết-cấu-hoa-văn-nhãn-lbp-256-chiều)
6. [Phần 3: Quản trị Cơ sở dữ liệu SQLite (`database.py` & `build_database.py`)](#6-phần-3-quản-trị-cơ-sở-dữ-liệu-sqlite-databasepy--build_databasepy)
7. [Phần 4: Bộ não so khớp & Tìm kiếm tương đồng (`search_engine.py`)](#7-phần-4-bộ-não-so-khớp--tìm-kiếm-tương-đồng-search_enginepy)
8. [Phần 5: Đánh giá thực nghiệm & Đo lường chất lượng (`evaluate_system.py`)](#8-phần-5-đánh-giá-thực-nghiệm--đo-lường-chất-lượng-evaluate_systempy)
9. [Phần 6: Giao diện Web trực quan tương tác (`app.py`)](#9-phần-6-giao-diện-web-trực-quan-tương-tác-apppy)
10. [BẢNG TRA CỨU CHI TIẾT CÁC CÔNG CỤ & PHƯƠNG THỨC TRONG CODE (API CHEATSHEET)](#10-bảng-tra-cứu-chi-tiết-các-công-cụ--phương-thức-trong-code-api-cheatsheet)
    * 10.1. [Các phương thức của thư viện OpenCV (`cv2`)](#101-các-phương-thức-của-thư-viện-opencv-cv2)
    * 10.2. [Các phương thức của thư viện NumPy (`np`)](#102-các-phương-thức-của-thư-viện-numpy-np)
    * 10.3. [Các phương thức của Cơ sở dữ liệu SQLite (`sqlite3`)](#103-các-phương-thức-của-cơ-sở-dữ-liệu-sqlite-sqlite3)
    * 10.4. [Các phương thức của giao diện Streamlit (`st`)](#104-các-phương-thức-của-giao-diện-streamlit-st)
    * 10.5. [Các phương thức vẽ biểu đồ Matplotlib (`plt`)](#105-các-phương-thức-vẽ-biểu-đồ-matplotlib-plt)
11. [Lời kết](#11-lời-kết)

---

## 1. TRIẾT LÝ HỆ THỐNG: MÁY TÍNH "NHÌN" VÀ "SO SÁNH" ẢNH NHƯ THẾ NÀO?

### 1.1. Bản chất bức ảnh trong mắt máy tính
Con người nhìn vào bức ảnh sẽ lập tức nhận ra: "Đây là một chai vang đỏ, dáng cao thon, nắp màu đen, nhãn màu trắng".  
Nhưng đối với máy tính:
> Một bức ảnh màu kích thước $640 \times 480$ chỉ là một **ma trận số 3 chiều** gồm $640$ hàng, $480$ cột và $3$ lớp màu (Blue, Green, Red).  
> Toàn bộ bức ảnh là $640 \times 480 \times 3 = 921.600$ con số nguyên từ $0$ đến $255$. Máy tính không hề biết con số nào là "thân chai", con số nào là "phông nền"!

### 1.2. Giải pháp: Biến ảnh thành "Vân tay số" (Feature Extraction)
Không thể so sánh từng điểm ảnh vì:
1. Quá chậm (so sánh gần 1 triệu số cho mỗi cặp ảnh $\implies$ nhân với 735 ảnh sẽ mất cả phút).
2. Rất dễ sai lệch: Chỉ cần góc chụp hơi lệch hoặc phóng to thu nhỏ một chút, từng điểm ảnh sẽ lệch vị trí ngay.

Do đó, máy tính sử dụng kỹ thuật **Trích xuất đặc trưng**:
* Nén 1 triệu con số của ảnh thành **4 dãy số ngắn gọn** (gọi là 4 vector đặc trưng).
* Giống như con người có các số đo nhận dạng: Chiều cao, Cân nặng, Vòng eo, Nhóm máu.
* Khi tìm kiếm, máy tính chỉ việc so sánh 4 dãy số này bằng đại số tuyến tính trong chưa đầy **$1$ mili-giây**!

```mermaid
flowchart TD
    subgraph PHA_1["Pha 1: Xây dựng CSDL (Chạy 1 lần ban đầu)"]
        IMG["735 Ảnh chai rượu (wine_images/)"] --> PRE["preprocessor.py\n(Tách nền trắng, tìm khung chai)"]
        PRE --> FEAT["feature_extractor.py\n(Đổi chai thành 4 dãy số: GCH, RCH, TP, LBP)"]
        FEAT --> DB["build_database.py\n(Lưu vĩnh viễn vào SQLite: wine_database.db)"]
    end

    subgraph PHA_2["Pha 2: Tìm kiếm tức thời (Mỗi khi người dùng tra cứu)"]
        Q["Ảnh người dùng tải lên"] --> PRE2["preprocessor.py"]
        PRE2 --> FEAT2["feature_extractor.py"]
        FEAT2 --> ENGINE["search_engine.py\n(So khớp ma trận với CSDL trong RAM)"]
        DB -.->|Nạp sẵn lên RAM| ENGINE
        ENGINE --> UI["app.py\n(Hiển thị Top 5 chai giống nhất lên Web)"]
    end
```

---

## 2. TỪ ĐIỂN THUẬT NGỮ & KHÁI NIỆM CỐT LÕI (GLOSSARY)

Phần này giải thích chi tiết các khái niệm thường gặp trong đề bài và báo cáo khoa học bằng ngôn ngữ dễ hiểu nhất:

### 2.1. CBIR là gì? So sánh với Text Search
* **TBIR (Text-Based Information Retrieval):** Tìm kiếm thông tin dựa trên văn bản (như Google Search). Bạn gõ từ khóa "Vang trắng Chardonnay", máy tính tìm các văn bản có chứa các từ khóa đó.
* **CBIR (Content-Based Image Retrieval - Tìm kiếm ảnh theo nội dung):** Tìm kiếm ảnh bằng chính nội dung thị giác (màu sắc, hình dạng, kết cấu) của một bức ảnh mẫu (Query Image) mà **không cần bất kỳ mô tả văn bản hay từ khóa nào**. Người dùng chỉ việc nộp 1 tấm ảnh chai rượu, hệ thống tự động tìm các chai rượu có ngoại quan tương tự (giống như tính năng Google Lens).

### 2.2. Độ đo Precision@K (P@1, P@3, P@5)
Trong bài toán tìm kiếm ảnh, Precision@K ($P@K$) là thước đo tiêu chuẩn để đánh giá xem trong Top $K$ kết quả trả về, có bao nhiêu phần trăm kết quả là **chính xác** (tức là cùng dòng rượu với ảnh mẫu):
$$\text{Precision@K} = \frac{\text{Số lượng kết quả đúng trong Top } K}{K}$$

* **P@1 (Precision at 1):** Chỉ xét riêng **ảnh đứng hạng #1** (ảnh giống nhất). 
  * Nếu ảnh #1 cùng danh mục rượu với ảnh truy vấn $\implies P@1 = 1.0$ ($100\%$).
  * Nếu ảnh #1 khác danh mục $\implies P@1 = 0.0$ ($0\%$).
* **P@3 (Precision at 3):** Xét trong **3 ảnh đầu tiên**:
  * Nếu cả 3 ảnh đều cùng loại rượu $\implies P@3 = 3/3 = 100\%$.
  * Nếu có 2 ảnh đúng $\implies P@3 = 2/3 \approx 66.67\%$.
  * Nếu có 1 ảnh đúng $\implies P@3 = 1/3 \approx 33.33\%$.
* **P@5 (Precision at 5):** Xét trong **5 ảnh đầu tiên** (Top 5 theo đúng yêu cầu đề bài môn học):
  * Tỷ lệ số ảnh đúng trên tổng số 5 ảnh trả về: $P@5 = \frac{\text{Số ảnh đúng}}{5}$.

### 2.3. Hệ quản trị Cơ sở dữ liệu (DBMS) & SQLite
* **Hệ quản trị CSDL (DBMS - Database Management System):** Phần mềm chuyên dụng để lưu trữ, tổ chức, bảo vệ và truy xuất dữ liệu một cách an toàn, nhanh chóng và có cấu trúc.
* **SQLite:** Là một hệ quản trị CSDL quan hệ (RDBMS) đặc biệt:
  * *Tự chứa (Self-contained) & Không cần máy chủ (Serverless):* Thay vì phải cài đặt một dịch vụ máy chủ nặng nề như MySQL, SQL Server hay Oracle, toàn bộ CSDL SQLite được nhúng gọn trong **một tệp tin duy nhất trên ổ cứng** (`wine_database.db`).
  * *Tương thích tiêu chuẩn ACID:* Đảm bảo tính toàn vẹn dữ liệu, không bị hỏng hóc khi mất điện đột ngột.
  * *Kiểu dữ liệu `BLOB` (Binary Large Object):* Cho phép lưu trữ các khối dữ liệu nhị phân thô (chuỗi byte của các mảng số thực float32) với tốc độ nạp/ghi cực nhanh.

### 2.4. Vector đặc trưng (Feature Vector) & Không gian đặc trưng
* **Vector đặc trưng (Feature Vector):** Một dãy gồm $N$ con số thực được sắp xếp theo thứ tự nhất định:
  $$\vec{v} = [x_1, x_2, x_3, \dots, x_N]$$
  Mỗi con số đại diện cho một đặc tính cụ thể của chai rượu (ví dụ tỷ lệ màu đỏ, độ rộng tại lát cắt thứ 50...).
* **Chiều không gian (Dimension):** Số lượng phần tử trong vector:
  * GCH có 128 số $\implies$ Vector 128 chiều.
  * RCH có 384 số $\implies$ Vector 384 chiều.
  * TP có 128 số $\implies$ Vector 128 chiều.
  * LBP có 256 số $\implies$ Vector 256 chiều.
* **Không gian đặc trưng (Feature Space):** Một không gian toán học trừu tượng có $N$ chiều. Mỗi chai rượu là **một điểm tọa độ** trong không gian này. Hai chai rượu trông càng giống nhau thì hai điểm tọa độ của chúng càng nằm gần nhau.

### 2.5. Không gian màu RGB vs HSV
* **RGB (Red - Green - Blue):** Hệ màu dùng cho thiết bị phát quang (màn hình tivi, máy tính). Trong RGB, thông tin về màu sắc và ánh sáng bị trộn lẫn với nhau. Cùng một chai rượu nhưng nếu chụp dưới ánh đèn mạnh, cả 3 số R, G, B đều tăng vọt $\implies$ máy tính nhận nhầm là màu khác.
* **HSV (Hue - Saturation - Value):** Không gian màu hình trụ mô phỏng trực giác mắt người:
  * **H (Hue - Sắc màu):** Góc màu trên vòng tròn sắc ký ($0^\circ \to 360^\circ$): Đỏ $\to$ Vàng $\to$ Lục $\to$ Lam $\to$ Tím. Đèn sáng hay tối thì góc màu $H$ hầu như giữ nguyên!
  * **S (Saturation - Độ bão hòa):** Độ đậm đặc tươi rói của màu sắc ($0\%$ là màu xám xịt, $100\%$ là màu tươi nguyên chất).
  * **V (Value - Giá trị độ sáng):** Cường độ ánh sáng của bóng đèn.
  * *Ý nghĩa:* Dùng HSV giúp hệ thống nhận diện màu rượu vang ổn định, bất chấp bức ảnh bị chụp sáng hay tối.

### 2.6. Lượng tử hóa màu sắc (Color Quantization)
Là kỹ thuật giảm bớt số lượng màu có thể có của ảnh bằng cách "nhóm" các sắc thái màu na ná nhau vào chung một chiếc rổ (gọi là Bin).
* Nếu để nguyên dải màu HSV: có $180 \times 256 \times 256 \approx 11.8$ triệu màu khác nhau $\implies$ ma trận quá lớn, không thể lưu trữ hay so sánh.
* Lượng tử hóa về 128 nhóm ($8 \text{ Hue} \times 4 \text{ Saturation} \times 4 \text{ Value}$): Thu gọn không gian màu xuống một vector 128 phần tử nhỏ gọn, vừa chống nhiễu ánh sáng vừa tăng tốc tìm kiếm hàng ngàn lần.

### 2.7. Độ đo tương đồng: Histogram Intersection & Jaccard/Ruzicka
* **Giao biểu đồ (Histogram Intersection - Áp dụng cho GCH, RCH, LBP):**
  $$\text{Sim}(Q, D) = \sum_{i} \min(Q_i, D_i)$$
  Đo phần diện tích chồng lấn giữa 2 biểu đồ phân bố màu. Hai chai cùng màu sắc thì $\text{Sim} \to 1.0$ ($100\%$).
* **Độ đo tương đồng Min-Max (Jaccard / Ruzicka Profile - Áp dụng cho dáng chai TP):**
  $$\text{Sim}_{\text{TP}} = \frac{\sum_{i} \min(Q_i, D_i)}{\sum_{i} \max(Q_i, D_i)}$$
  So sánh độ dày mỏng của đường cong thân chai từ đỉnh đến đáy. Tỷ số này đo mức độ tương thích về hình học.

### 2.8. Hình thái học toán học (Mathematical Morphology)
Lý thuyết xử lý hình học dựa trên tập hợp và cấu trúc không gian:
* **Dilation (Giãn nở $\oplus$):** Làm phình to vùng đối tượng màu trắng, lấp đầy các lỗ thủng nhỏ và nối liền các khe nứt đứt đoạn.
* **Erosion (Co ngót $\ominus$):** Thu nhỏ vùng đối tượng, bào mòn các pixel rìa mép.
* **Closing (Phép đóng):** Thực hiện **Dilation trước rồi Erosion sau**: $(A \oplus B) \ominus B$. Hàn kín các khe hở do ánh đèn phản chiếu trên vỏ chai thủy tinh mà không làm biến đổi kích thước thật của chai.

### 2.9. Thành phần liên thông (Connected Components)
Là một tập hợp các điểm ảnh liền kề nhau có cùng giá trị (cùng là màu trắng). Thuật toán này giúp máy tính phân biệt được đâu là "hòn đảo lớn nhất" (thân chai rượu) và đâu là "những hạt bụi rác li ti" (đốm xám ngoài nền) để lọc sạch mặt nạ.

### 2.10. Nhóm tương đồng thị giác & Ma trận nhầm lẫn
* **Nhóm tương đồng thị giác (Visual Grouping):** Trong sản xuất rượu, nhiều dòng rượu khác tên thương mại nhưng có **ngoại quan vỏ chai y hệt nhau**:
  * *Nhóm Sparkling Wine (Vang sủi bọt/nổ):* Gồm `Champagne` và `Spark` (cùng dùng chai thủy tinh dày chịu áp suất cao, vai xuôi, cổ bọc giấy bạc, nắp kim loại có rọ sắt).
  * *Nhóm Fortified Wine (Vang cường hóa):* Gồm `Port` và `Sherry` (cùng dùng chai thủy tinh tối màu, thân trụ ngắn, nút bần đóng seal sẫm màu).
  * *Nhóm White Wine (Vang trắng):* Dáng chai thon dài, nước rượu sáng màu.
  Khi đánh giá hệ thống theo ngoại quan thị giác, nếu máy tính tìm thấy một chai `Spark` cho truy vấn `Champagne`, về mặt thị giác máy tính là **chính xác tuyệt đối** vì chúng cùng phom dáng chai.
* **Ma trận nhầm lẫn (Confusion Matrix):** Bảng vuông $5 \times 5$ thống kê chi tiết: Hàng đại diện cho dòng rượu gốc của ảnh mẫu, Cột đại diện cho dòng rượu mà hệ thống tìm ra ở vị trí Top 1. Giúp ta thấy rõ tỷ lệ hệ thống nhận diện đúng và những dòng rượu nào hay bị "nhầm lẫn" thị giác với nhau.

---

## 3. BẢN ĐỒ CẤU TRÚC THƯ MỤC `code/` VÀ VAI TRÒ TỪNG FILE

Dự án được thiết kế theo mô hình phân tách trách nhiệm (Modular Architecture) gồm 8 file mã nguồn chính:

```
d:\project\BTL-CSDLDPT\code/
├── config.json            # File cấu hình tham số đặc trưng, phân cụm và trọng số
├── cbir_config.py         # Đọc, kiểm tra cấu hình và tính số chiều vector
├── preprocessor.py        # Tiền xử lý: Tách nền trắng, tìm Bounding Box, chia vùng ngang
├── feature_extractor.py   # Trích xuất 4 vector: GCH, RCH, TP, LBP
├── tp_clustering.py       # Phân cụm K-Medoids trên TP và lọc cụm ứng viên khi truy vấn
├── database.py            # Quản trị SQLite: Lưu trữ BLOB, mã cụm, nạp ứng viên
├── build_database.py      # Dây chuyền tự động: Quét 735 ảnh, phân cụm và nạp vào SQLite
├── search_engine.py       # Bộ não so khớp: Giao biểu đồ, Ruzicka TP, Fusion Top-K
├── evaluate_system.py     # Đánh giá cấu hình hiện tại theo bộ điểm tham chiếu
├── test_query.py          # Kiểm thử nhanh bằng giao diện dòng lệnh (CLI)
├── tests/                 # Bộ kiểm thử tự động (unittest)
├── app.py                 # Ứng dụng Web tương tác Streamlit
├── README.md              # Tài liệu kỹ thuật cập nhật và cấu trúc CSDL
└── wine_database.db       # Cơ sở dữ liệu SQLite chứa 735 bản ghi và ma trận đặc trưng
```

---

## 4. PHẦN 1: TIỀN XỬ LÝ & PHÂN ĐOẠN CHAI RƯỢU (`preprocessor.py`)

File này đóng vai trò "dọn dẹp mặt bằng": nhận một bức ảnh thô và tạo ra mặt nạ nhị phân chỉ giữ lại đúng thân chai rượu.

### 4.1. Mổ xẻ chi tiết từng dòng code trong hàm `segment_bottle`

```python
def segment_bottle(img_bgr, white_threshold=240):
    h, w = img_bgr.shape[:2]
```

#### Bước 1: Lọc thô tất cả các điểm ảnh màu trắng
```python
is_white = np.all(img_bgr >= white_threshold, axis=2).astype(np.uint8) * 255
```
* **Công cụ:** NumPy (`np.all`, `.astype(np.uint8)`).
* **Cơ chế hoạt động:**
  * `img_bgr >= 240` so sánh từng điểm ảnh.
  * Tham số `axis=2` bắt buộc cả 3 kênh Đỏ, Xanh lá, Xanh lam đều phải $\ge 240$ (phép logic `AND`: $B \ge 240 \land G \ge 240 \land R \ge 240$). Điều này giúp chỉ nhận đúng màu trắng hoặc trắng ngà của nền studio, tránh nhận nhầm các màu vàng rực hay xanh nhạt.
  * `.astype(np.uint8) * 255`: Đổi giá trị `True` thành `255` (màu trắng), `False` thành `0` (màu đen). Mảng này chứa cả nền ngoài lẫn nhãn trắng trong chai.

#### Bước 2: Loang màu (FloodFill) từ 8 điểm biên để đánh dấu nền ngoài
```python
flood_mask = np.zeros((h + 2, w + 2), np.uint8)
bg_flood = is_white.copy()

seed_points = [
    (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
    (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)
]
for sx, sy in seed_points:
    if bg_flood[sy, sx] == 255:
        cv2.floodFill(bg_flood, flood_mask, (sx, sy), 128)
        
is_external_bg = (bg_flood == 128)
bottle_mask = (~is_external_bg).astype(np.uint8)
```
* **Công cụ:** OpenCV (`cv2.floodFill`), NumPy (`np.zeros`, `.copy()`, toán tử đảo bit `~`).
* **Giải thích chi tiết 3 câu hỏi lớn:**
  1. *Tại sao `flood_mask` lại có kích thước `(h + 2, w + 2)`?*
     OpenCV yêu cầu thêm viền đệm 1 pixel xung quanh toàn bộ 4 cạnh để thuật toán loang duyệt chỉ số cực nhanh mà không bị lỗi tràn biên mảng (bound checking).
  2. *Tại sao lại nhuộm thành số `128`? Vỏ chai có bị nhầm nếu có độ sáng = 128 không?*
     **Hoàn toàn không!** Vì mảng `bg_flood` trước khi loang chỉ có đúng 2 giá trị: `0` (toàn bộ vỏ chai/đối tượng) và `255` (các vùng màu trắng). Số `128` được chọn làm một giá trị thứ 3 đóng vai trò "cờ đánh dấu" (flag) cho vùng nền ngoài đã loang qua. Vỏ chai đang mang giá trị `0`, không bao giờ bị đổi thành `128`.
  3. *Tại sao loang từ 8 điểm mà không phải 1 điểm?*
     Nếu chai rượu chạm đáy ảnh, thân chai sẽ trở thành bức tường chia đôi nền ảnh làm 2 nửa độc lập (trái và phải). Nếu chỉ loang từ góc trên-trái `(0, 0)`, nước loang chỉ phủ nửa bên trái rồi dừng lại ở thân chai; nửa bên phải không được loang tới sẽ bị nhận nhầm là chai rượu! 8 điểm bao quanh 4 phía đảm bảo mọi ngóc ngách ngoài chai đều được phủ kín.
* **Đảo ngược mặt nạ (`~is_external_bg`):** Vùng nào bị nhuộm 128 (nền ngoài) biến thành `0` (nền). Toàn bộ thân chai và nhãn trắng bên trong (không bị loang tới) biến thành `1` (chai rượu). Nhãn trắng được bảo toàn nguyên vẹn 100%!

#### Bước 3: Hàn kín khe nứt bằng phép Đóng hình thái học (Morphological Close)
```python
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
bottle_mask = cv2.morphologyEx(bottle_mask, cv2.MORPH_CLOSE, kernel)
```
* **Công cụ:** OpenCV (`cv2.getStructuringElement`, `cv2.morphologyEx`).
* **Cơ chế hoạt động:**
  * Thủy tinh bóng phản chiếu ánh đèn có thể tạo ra các khe hở đứt đoạn li ti cắt ngang viền chai.
  * Phép Đóng (`Close`) là sự kết hợp: **Giãn nở (Dilation) trước, Co ngót (Erosion) sau** với ma trận vuông $7 \times 7$.
  * Phép Giãn nở làm mép chai phình nhẹ ra và hàn liền các khe nứt lại với nhau; phép Co ngót ngay sau đó sẽ thu chai về đúng kích thước ban đầu. Kết quả: viền chai trơn nhẵn và không còn khe hở.

#### Bước 4: Giữ lại vật thể lớn nhất, xóa sạch bụi bẩn ngoài nền
```python
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bottle_mask)
if num_labels > 1:
    max_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bottle_mask = (labels == max_label).astype(np.uint8)
```
* **Công cụ:** OpenCV (`cv2.connectedComponentsWithStats`), NumPy (`np.argmax`).
* **Cơ chế hoạt động:** Hàm này đánh số nhãn cho tất cả các "hòn đảo" pixel độc lập (nhãn 0 là nền đen, nhãn 1, 2, 3... là các vật thể).
* `np.argmax(stats[1:, cv2.CC_STAT_AREA])` tìm vật thể có diện tích lớn nhất (chính là chai rượu). Toàn bộ các đốm xám, bóng đổ li ti ngoài nền bị loại bỏ hoàn toàn.

#### Bước 5: Xác định hộp bao Bounding Box
```python
ys, xs = np.where(bottle_mask > 0)
ymin, ymax = int(np.min(ys)), int(np.max(ys))
xmin, xmax = int(np.min(xs)), int(np.max(xs))
return bottle_mask, (xmin, ymin, xmax, ymax)
```
* **Công cụ:** NumPy (`np.where`, `np.min`, `np.max`).
* **Cơ chế:** `np.where(bottle_mask > 0)` trích xuất danh sách tất cả các tọa độ hàng `ys` và cột `xs` thuộc về chai rượu. Giá trị nhỏ nhất và lớn nhất chính là 4 cạnh của hình chữ nhật bao quanh chai: $B = (x_{\min}, y_{\min}, x_{\max}, y_{\max})$.

---

## 5. PHẦN 2: TRÍCH XUẤT 4 BỘ "VÂN TAY SỐ" (`feature_extractor.py`)

File này là trái tim của việc hiểu nội dung ảnh, biến một bức ảnh chai rượu thành 4 dãy số toán học độc lập.

---

### 5.1. Lượng tử hóa màu HSV (`quantize_hsv`)

Trước khi tính màu sắc, ảnh phải được gom từ gần 12 triệu màu về đúng **128 nhóm màu** cơ bản:

```python
def quantize_hsv(hsv_img):
    h_channel = hsv_img[:, :, 0].astype(np.int32)
    s_channel = hsv_img[:, :, 1].astype(np.int32)
    v_channel = hsv_img[:, :, 2].astype(np.int32)
    
    h_bin = np.clip(h_channel * 8 // 180, 0, 7)
    s_bin = np.clip(s_channel * 4 // 256, 0, 3)
    v_bin = np.clip(v_channel * 4 // 256, 0, 3)
    
    color_bins = h_bin * 16 + s_bin * 4 + v_bin
    return color_bins
```

* **Công cụ:** NumPy (`.astype(np.int32)`, `np.clip`).
* **Giải thích chi tiết:**
  1. Kênh $H \in [0, 180)$ chia làm **8 nhóm** $\implies$ $h\_bin \in [0, 7]$.
  2. Kênh $S \in [0, 256)$ chia làm **4 nhóm** $\implies$ $s\_bin \in [0, 3]$.
  3. Kênh $V \in [0, 256)$ chia làm **4 nhóm** $\implies$ $v\_bin \in [0, 3]$.
  4. Tổng số nhóm màu: $8 \times 4 \times 4 = 128$ nhóm màu (đánh số từ $0$ đến $127$).
  5. Công thức `h_bin * 16 + s_bin * 4 + v_bin` trải phẳng không gian 3D $(8, 4, 4)$ thành số nguyên 1 chiều từ $0$ đến $127$.  
     *Ví dụ:* Một điểm ảnh có $(h\_bin=2, s\_bin=1, v\_bin=3)$ sẽ có mã màu duy nhất:  
     $$\text{mã màu} = 2 \times 16 + 1 \times 4 + 3 = 39$$

---

### 5.2. Đặc trưng 1: Màu sắc toàn cục GCH (128 chiều)

```python
def extract_gch(hsv_img, mask):
    color_bins = quantize_hsv(hsv_img)
    bottle_pixels = color_bins[mask > 0]
    
    hist = np.bincount(bottle_pixels, minlength=128).astype(np.float32)
    total_pixels = len(bottle_pixels)
    if total_pixels > 0:
        hist /= total_pixels
        
    return hist
```

* **Công cụ:** NumPy Boolean Indexing (`mask > 0`), `np.bincount`, ép kiểu `float32`.
* **Cơ chế hoạt động:**
  1. `color_bins[mask > 0]`: Chỉ giữ lại các mã màu nằm bên trong thân chai. Toàn bộ nền trắng bên ngoài bị loại bỏ.
  2. `np.bincount(bottle_pixels, minlength=128)`: Chuẩn bị 128 chiếc rổ (từ 0 đến 127). Quét qua từng điểm ảnh trong chai rượu, điểm nào mang mã màu 39 thì ném vào rổ 39.
  3. `hist /= total_pixels` (Chuẩn hóa): Chia số đếm ở mỗi rổ cho tổng số điểm ảnh của chai. Biến số đếm thành **tỷ lệ phần trăm** (tổng cả 128 rổ luôn bằng đúng $1.0$). Nhờ đó, chai chụp gần hay chụp xa đều cho ra cùng một tỷ lệ màu như nhau!

---

### 5.3. Đặc trưng 2: Bố cục màu 3 vùng RCH (384 chiều)

GCH chỉ biết "trong chai có màu gì", nhưng không biết màu đó nằm ở đâu (ở nắp, ở thân hay ở đáy). RCH giải quyết nhược điểm này bằng cách chia chai thành 3 khúc:

```python
def extract_rch(hsv_img, mask, bbox):
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    y1 = ymin + hb // 3
    y2 = ymin + (2 * hb) // 3
    ...
```

```
   ┌───────────────┐
   │ Vùng 1: Cổ/Nắp│ ──> Trích xuất 128 số màu GCH của Vùng 1
   ├───────────────┤
   │ Vùng 2: Thân  │ ──> Trích xuất 128 số màu GCH của Vùng 2
   ├───────────────┤
   │ Vùng 3: Đáy   │ ──> Trích xuất 128 số màu GCH của Vùng 3
   └───────────────┘
   Ghép nối (np.concatenate): 128 + 128 + 128 = 384 con số!
```

* **Công cụ:** NumPy (`np.zeros_like`, `np.bincount`, `np.concatenate`).
* **Tác dụng:** Giúp phân biệt cực tốt giữa chai "nắp đỏ - thân xanh" với chai "nắp xanh - thân đỏ", điều mà GCH toàn cục không thể phân biệt được.

---

### 5.4. Đặc trưng 3: Biên dạng dáng chai TP (128 chiều)

TP (Thickness Profile) không quan tâm màu sắc, chỉ quan tâm đến **đường cong hình học** của chai rượu:

```python
def extract_tp(mask, bbox, num_slices=128):
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    
    slices = np.array_split(np.arange(ymin, ymax + 1), num_slices)
    tp = np.zeros(num_slices, dtype=np.float32)
    
    for i, rows in enumerate(slices):
        row_widths = []
        for r in rows:
            cols = np.where(mask[r, :] > 0)[0]
            if len(cols) > 0:
                row_widths.append(cols[-1] - cols[0] + 1)
            else:
                row_widths.append(0)
        w_i = float(np.mean(row_widths)) if len(row_widths) > 0 else 0.0
        tp[i] = w_i / max(hb, 1)
        
    return tp
```

* **Công cụ:** NumPy (`np.array_split`, `np.where`, `np.mean`).
* **Cơ chế hoạt động:**
  1. `np.array_split` cắt chiều cao thân chai thành đúng 128 lát cắt ngang liên tiếp từ đỉnh nắp xuống đáy.
  2. Tại mỗi lát cắt, `np.where(mask[r, :] > 0)[0]` tìm điểm xa nhất bên trái (`cols[0]`) và xa nhất bên phải (`cols[-1]`). Chiều rộng tại hàng đó là: $w = cols[-1] - cols[0] + 1$.
  3. Lấy chiều rộng trung bình $w_i$ chia cho chiều cao chai $H_b$ để chuẩn hóa: $t_i = w_i / H_b$.
* **Kết quả:** Một vector gồm 128 con số mô tả chính xác dáng chai phình to ở đâu, thon nhỏ ở đâu (ví dụ: chai Bordeaux vai ngang, chai Burgundy vai xuôi, hay chai Champagne thân mập).

---

### 5.5. Đặc trưng 4: Kết cấu hoa văn nhãn LBP (256 chiều)

LBP (Local Binary Pattern) dùng để "đọc" các họa tiết vi mô, logo, hoa văn in nổi và chữ viết trên nhãn chai:

```python
def extract_lbp(gray_img, mask, bbox):
    ...
    # 8 hướng lân cận theo chiều kim đồng hồ
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    
    # Tính mã LBP trên toàn ảnh mức xám
    center = gray_int[1:h-1, 1:w-1]
    code = np.zeros(center.shape, dtype=np.int32)
    for bit_idx, (dy, dx) in enumerate(shifts):
        neighbor = gray_int[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        code |= ((neighbor >= center).astype(np.int32) << (7 - bit_idx))
    lbp_map[1:h-1, 1:w-1] = code
```

```
   So sánh tâm với 8 láng giềng:
   [120] [200] [90 ]         [0] [1] [0]
   [110] [150] [160]   ──>   [0] [X] [1]   ──> Ghép 8 bit thành số nguyên từ 0 - 255
   [180] [140] [130]         [1] [0] [0]
```

* **Cải tiến khắc phục lỗi nhiễm nền quan trọng:**
  ```python
  # Co mặt nạ 1 pixel để đảm bảo cả tâm và 8 láng giềng đều nằm trong thân chai
  kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
  eroded_mask = cv2.erode((mask > 0).astype(np.uint8), kernel_3x3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
  target_mask = np.zeros_like(eroded_mask)
  target_mask[y1 : ymax + 1, :] = eroded_mask[y1 : ymax + 1, :]
  ```
  Nếu không co mặt nạ, các điểm ở mép viền chai sẽ so sánh với nền trắng bên ngoài ($\approx 255$), làm hỏng biểu đồ hoa văn nhãn. Nhờ phép `cv2.erode` $3 \times 3$, sai lệch LBP do màu nền gây ra giảm về **$0.00000000$**.
* Thống kê tần suất xuất hiện của 256 mẫu hoa văn bằng `np.bincount` và chuẩn hóa về tổng bằng 1.0.

---

## 6. PHẦN 3: QUẢN TRỊ CƠ SỞ DỮ LIỆU SQLITE (`database.py` & `build_database.py`)

### 6.1. Tại sao lại dùng SQLite?
* SQLite là hệ CSDL nhúng siêu gọn nhẹ, lưu trữ toàn bộ trong 1 file duy nhất `wine_database.db`.
* Không cần cài đặt máy chủ (server), chỉ cần copy thư mục dự án sang máy tính khác là chạy ngay lập tức.

### 6.2. Cách lưu trữ thông minh: Kiểu dữ liệu `BLOB`
Một câu hỏi lớn: *Làm thế nào để lưu 4 dãy số (128 số, 384 số, 128 số, 256 số) vào bảng CSDL?*
* Nếu lưu dưới dạng chữ (JSON hay String dạng `"[0.012, 0.045, ...]"`): Tốn hàng chục Megabyte văn bản, mỗi lần đọc phải giải mã chuỗi rất chậm chạp.
* **Cách làm trong code:** Chuyển đổi mảng số NumPy thành chuỗi byte nhị phân thô bằng lệnh:
  ```python
  gch_blob = np.ascontiguousarray(gch, dtype=np.float32).tobytes()
  ```
  Lưu thẳng chuỗi byte này vào cột kiểu `BLOB` (Binary Large Object) của SQLite.
* Khi nạp lên RAM: Dùng hàm `np.frombuffer(row['gch_blob'], dtype=np.float32)` để tái tạo mảng chỉ trong $1$ micro-giây!

### 6.3. Nạp toàn bộ dữ liệu lên RAM (`load_all_features_matrix`)
Để đạt tốc độ tìm kiếm dưới $1$ mili-giây, hệ thống không bao giờ tra cứu đĩa từng ảnh khi tìm kiếm:
* Khi khởi động, hàm `load_all_features_matrix` đọc toàn bộ 735 bản ghi và dùng `np.vstack` xếp chồng thành 4 ma trận khổng lồ nằm sẵn trong RAM:
  * `matrices['gch']`: Ma trận kích thước $(735, 128)$.
  * `matrices['rch']`: Ma trận kích thước $(735, 384)$.
  * `matrices['tp']`: Ma trận kích thước $(735, 128)$.
  * `matrices['lbp']`: Ma trận kích thước $(735, 256)$.

---

## 7. PHẦN 4: BỘ NÃO SO KHỚP & TÌM KIẾM TƯƠNG ĐỒNG (`search_engine.py`)

Khi người dùng đưa vào một ảnh truy vấn $Q$, file này thực hiện so khớp ma trận và trả về Top 5.

### 7.1. Công thức so khớp màu sắc: Giao biểu đồ (Histogram Intersection)
Áp dụng cho GCH, RCH và LBP:
```python
@staticmethod
def calc_histogram_intersection(query_vec, matrix):
    return np.sum(np.minimum(matrix, query_vec), axis=1)
```
* **Công thức toán học:**
  $$\text{Sim}(Q, D) = \sum_{i} \min(Q_i, D_i)$$
* **Ý nghĩa:** So sánh từng cột màu giữa ảnh truy vấn $Q$ và ảnh trong kho $D$, lấy phần giao nhau nhỏ hơn. Vì hai vector đều đã chuẩn hóa có tổng bằng 1.0, điểm tương đồng $\text{Sim}$ sẽ luôn nằm trong khoảng $[0.0, 1.0]$ ($0\%$ đến $100\%$).
* `np.minimum` và `np.sum(..., axis=1)` tính toán đồng thời trên cả 735 hàng ma trận trong chớp mắt (chỉ mất $0.08$ ms).

### 7.2. Công thức so khớp dáng chai: Tương đồng Min-Max (Jaccard / Ruzicka Profile)
Áp dụng riêng cho biên dạng chiều rộng dáng chai TP:
```python
@staticmethod
def calc_tp_similarity(query_tp, tp_matrix):
    min_sum = np.sum(np.minimum(tp_matrix, query_tp), axis=1)
    max_sum = np.sum(np.maximum(tp_matrix, query_tp), axis=1)
    max_sum = np.where(max_sum == 0, 1e-6, max_sum)
    return min_sum / max_sum
```
* **Công thức toán học:**
  $$\text{Sim}_{\text{TP}} = \frac{\sum_{i=1}^{128} \min(Q_i, D_i)}{\sum_{i=1}^{128} \max(Q_i, D_i)}$$
* **Ý nghĩa:** Phản ánh tỷ lệ trùng khớp về độ dày mỏng của đường cong chai từ trên xuống dưới. Hai chai có phom dáng càng giống nhau thì $\min$ và $\max$ càng tiến sát nhau, tỷ số tiến gần đến $1.0$.

### 7.3. Tổng hợp đa đặc trưng theo trọng số (Multi-feature Fusion)
```python
sim_total = (
    w_gch * sim_gch +
    w_rch * sim_rch +
    w_tp * sim_tp +
    w_lbp * sim_lbp
)
```
* Hệ thống cho phép người dùng tùy ý quyết định yếu tố nào quan trọng hơn:
  * Muốn tìm chai cùng phom dáng: Tăng trọng số $w_{\text{TP}}$.
  * Muốn tìm chai cùng hoa văn nhãn: Tăng trọng số $w_{\text{LBP}}$.
* **Tối ưu tốc độ:** Nếu một trọng số bằng 0 (ví dụ $w_{\text{GCH}} = 0$), hệ thống tự động bỏ qua phép tính ma trận đó để tiết kiệm thời gian CPU.

### 7.4. Lọc Top 5 bằng `np.argpartition`
Thay vì dùng `np.argsort` sắp xếp lại toàn bộ 735 ảnh (tốn chi phí), hệ thống dùng `np.argpartition`:
```python
cand_count = min(top_k + 2, num_items)
partitioned_idx = np.argpartition(-sim_total, cand_count - 1)[:cand_count]
sorted_indices = partitioned_idx[np.argsort(-sim_total[partitioned_idx])]
```
Nó chỉ chọn ra nhóm ứng viên điểm cao nhất rồi mới sắp xếp đúng nhóm nhỏ đó, giúp thuật toán đạt độ phức tạp tối ưu.

---

## 8. PHẦN 5: ĐÁNH GIÁ THỰC NGHIỆM & ĐO LƯỜNG CHẤT LƯỢNG (`evaluate_system.py`)

File này đóng vai trò "giám khảo độc lập", tự động lấy lần lượt từng ảnh trong 735 ảnh làm ảnh truy vấn và kiểm tra độ chính xác:

### 8.1. Kết quả đo đạc thực tế trên toàn bộ 735 ảnh
Chạy lệnh `python code/evaluate_system.py` cho kết quả:
* **Đặc trưng dáng chai (TP):** Đạt độ chính xác cao nhất: **$P@1 = 83.67\%$**, $P@3 = 80.27\%$.
* **Mô hình kết hợp (Fusion):** Đạt $P@1 = 77.01\%$, $P@3 = 72.79\%$.
* **Theo nhóm tương đồng ngoại quan (Visual Grouping):** Đạt **$P@1 = 86.26\%$**, $P@3 = 83.17\%$ (khi gộp các dòng rượu có cùng ngoại quan chai như Champagne và Spark).
* **Thời gian tìm kiếm trung bình:** Chỉ **$0.54\text{ ms}$** cho mỗi lượt truy vấn trên toàn bộ 735 ảnh!

---

## 9. PHẦN 6: GIAO DIỆN WEB TRỰC QUAN TƯƠNG TÁC (`app.py`)

File này xây dựng trang web bằng thư viện **Streamlit** (`st`).

```
┌──────────────────────────────┬──────────────────────────────────────────────────────┐
│  ⚙️ THANH CẤU HÌNH (Sidebar) │  🍷 CBIR - HỆ TÌM KIẾM ẢNH CHAI RƯỢU TƯƠNG ĐỒNG     │
│                              ├──────────────────────────────────────────────────────┤
│ 1. Màu 3 vùng (RCH): [0.35]  │ [Tab 1: Tìm kiếm]  [Tab 2: CSDL]  [Tab 3: Đánh giá]  │
│ 2. Dáng chai  (TP) : [0.30]  │                                                      │
│ 3. Vân nhãn   (LBP): [0.20]  │ 1. Minh họa trung gian:                             │
│ 4. Màu chung  (GCH): [0.15]  │   - Ảnh gốc  |  Bounding Box  |  Mặt nạ nhị phân     │
│                              │   - 4 Đồ thị phân bố đặc trưng (GCH, RCH, TP, LBP)   │
│ Top K kết quả: [5]           │                                                      │
│                              │ 2. Top 5 ảnh giống nhất:                             │
│ [🔄 Làm mới CSDL]            │   #1 (85%)   #2 (79%)   #3 (74%)   #4 (71%)   #5 (68%) │
└──────────────────────────────┴──────────────────────────────────────────────────────┘
```

### Các kỹ thuật nổi bật trong `app.py`:
1. **Cache đồng bộ mtime (`_load_search_engine`):** Dùng decorator `@st.cache_resource` để giữ engine trong RAM. Khi file CSDL `wine_database.db` bị thay đổi ở ngoài, web tự động nạp lại CSDL mới.
2. **Tối ưu tốc độ cho ảnh mẫu:** Khi người dùng chọn ảnh mẫu có sẵn trong CSDL, hệ thống dùng hàm `engine.get_sample_features` để lấy ngay 4 vector có sẵn từ RAM mà không cần đọc lại ảnh từ đĩa hay chạy lại tiền xử lý $\rightarrow$ Tìm kiếm phản hồi ngay lập tức trong $0.5$ ms.
3. **Quản lý trạng thái thông minh (`current_query_key`):**
   ```python
   current_query_key = (input_source, query_id, weights_key, int(top_k))
   trigger_search = btn_search or ('last_query_key' not in st.session_state) or (st.session_state.get('last_query_key') != current_query_key)
   ```
   Tự động cập nhật kết quả ngay khi bạn đổi ảnh trong danh sách, kéo thanh trượt chỉnh trọng số hoặc đổi Top-K mà không bao giờ bị mất kết quả khi tải lại trang.

---

## 10. BẢNG TRA CỨU CHI TIẾT CÁC CÔNG CỤ & PHƯƠNG THỨC TRONG CODE (API CHEATSHEET)

Dưới đây là bảng tra cứu chi tiết toàn bộ các phương thức, cú pháp, tham số đầu vào và giá trị trả về của từng công cụ được sử dụng trong codebase:

### 10.1. Các phương thức của thư viện OpenCV (`cv2`)

| Phương thức & Cú pháp | Các tham số đầu vào chi tiết | Giá trị trả về | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- | :--- |
| **`cv2.imread(filename, flags=cv2.IMREAD_COLOR)`** | • `filename` *(str)*: Đường dẫn tới tệp ảnh.<br>• `flags` *(int)*: Cờ đọc ảnh (mặc định đọc màu 3 kênh BGR). | Mảng NumPy 3D `(H, W, 3)` kiểu `uint8` hoặc `None` nếu lỗi file. | Đọc ảnh chai rượu từ đĩa trong `preprocessor.py`, `build_database.py`, `app.py`. |
| **`cv2.cvtColor(src, code)`** | • `src` *(ndarray)*: Ảnh gốc đầu vào.<br>• `code` *(int)*: Hằng số chuyển đổi màu: `cv2.COLOR_BGR2HSV`, `cv2.COLOR_BGR2GRAY`, `cv2.COLOR_BGR2RGB`. | Mảng NumPy ảnh mới sau khi đổi hệ màu. | Đổi BGR sang HSV để tính màu sắc; đổi sang Gray để tính LBP; đổi sang RGB để vẽ ảnh trên Web. |
| **`cv2.floodFill(image, mask, seedPoint, newVal)`** | • `image` *(ndarray 2D)*: Ảnh nhị phân `bg_flood` cần loang.<br>• `mask` *(ndarray)*: Mảng đệm kích thước `(h+2, w+2)`.<br>• `seedPoint` *(tuple (x, y))*: Tọa độ hạt giống xuất phát.<br>• `newVal` *(int)*: Giá trị màu mới để nhuộm (`128`). | Tuple `(retval, image, mask, rect)`. Sửa đổi trực tiếp mảng `image`. | Loang màu từ 8 điểm biên ngoài để đánh dấu nền studio mà không chạm vào nhãn trắng trong `segment_bottle`. |
| **`cv2.getStructuringElement(shape, ksize)`** | • `shape` *(int)*: Hình dạng kernel (`cv2.MORPH_RECT`).<br>• `ksize` *(tuple (w, h))*: Kích thước ma trận (`(7, 7)` hoặc `(3, 3)`). | Ma trận NumPy 2D `uint8` chứa các giá trị 1 và 0. | Tạo phần tử cấu trúc vuông $7 \times 7$ cho phép Đóng và $3 \times 3$ cho phép Co mặt nạ LBP. |
| **`cv2.morphologyEx(src, op, kernel)`** | • `src` *(ndarray)*: Mặt nạ ảnh đầu vào.<br>• `op` *(int)*: Loại phép biến đổi (`cv2.MORPH_CLOSE` - phép Đóng).<br>• `kernel` *(ndarray)*: Ma trận cấu trúc từ hàm trên. | Mảng NumPy 2D mặt nạ sau khi biến đổi hình thái học. | Hàn kín các khe nứt đứt đoạn do ánh đèn phản chiếu trên viền chai thủy tinh trong `segment_bottle`. |
| **`cv2.erode(src, kernel, borderType, borderValue)`** | • `src` *(ndarray)*: Mặt nạ nhị phân chai rượu.<br>• `kernel` *(ndarray)*: Ma trận $3 \times 3$ toàn số 1.<br>• `borderType` *(int)*: Kiểu biên `BORDER_CONSTANT`.<br>• `borderValue` *(int)*: Giá trị ngoài biên $= 0$. | Mảng NumPy 2D mặt nạ bị co nhỏ lại 1 pixel ở viền ngoài. | Co mặt nạ chai 1 pixel trong `extract_lbp` để triệt tiêu hoàn toàn việc 8 láng giềng đọc nhầm nền trắng. |
| **`cv2.connectedComponentsWithStats(image)`** | • `image` *(ndarray 2D uint8)*: Mặt nạ nhị phân đối tượng. | Tuple 4 phần tử: `(num_labels, labels, stats, centroids)`.<br>`stats` là ma trận `(num_labels, 5)`. | Phân tích các đảo pixel độc lập, lấy diện tích `stats[:, CC_STAT_AREA]` để giữ lại đúng thân chai và xóa sạch rác. |
| **`cv2.rectangle(img, pt1, pt2, color, thickness)`** | • `img` *(ndarray)*: Ảnh cần vẽ.<br>• `pt1, pt2` *(tuple)*: Tọa độ góc trên-trái và dưới-phải.<br>• `color` *(tuple BGR)*: Màu vẽ (ví dụ xanh lá `(0, 200, 0)`).<br>• `thickness` *(int)*: Độ dày nét vẽ (2 px). | Sửa đổi trực tiếp ảnh `img`. | Vẽ khung hình chữ nhật Bounding Box xanh lá bao quanh chai trong hàm `draw_bounding_box_and_regions`. |
| **`cv2.line(img, pt1, pt2, color, thickness)`** | • `img` *(ndarray)*: Ảnh cần vẽ.<br>• `pt1, pt2` *(tuple)*: Tọa độ 2 đầu đoạn thẳng.<br>• `color, thickness`: Màu sắc và độ dày nét vẽ. | Sửa đổi trực tiếp ảnh `img`. | Vẽ 2 đường ngang phân cách 3 dải Cổ - Thân - Đáy chai trên giao diện Web. |
| **`cv2.putText(img, text, org, fontFace, fontScale, color, thickness)`** | • `text` *(str)*: Chuỗi chữ cần in.<br>• `org` *(tuple (x, y))*: Tọa độ góc dưới-trái của dòng chữ.<br>• `fontFace` *(int)*: Phông chữ (`FONT_HERSHEY_SIMPLEX`).<br>• `fontScale, color, thickness`: Tỷ lệ cỡ chữ, màu và độ đậm nét. | Sửa đổi trực tiếp ảnh `img`. | Ghi chữ chú thích "Vung 1 (Co/Nap)", "Vung 2 (Than/Nhan)", "Vung 3 (Day)" lên bức ảnh minh họa. |
| **`cv2.imdecode(buf, flags)`** | • `buf` *(ndarray 1D uint8)*: Chuỗi byte thô của file ảnh.<br>• `flags` *(int)*: Cờ đọc ảnh màu `IMREAD_COLOR`. | Mảng NumPy ảnh màu 3D BGR. | Giải mã ảnh khi người dùng tải tệp ảnh từ máy tính lên trình duyệt web trong `app.py`. |

---

### 10.2. Các phương thức của thư viện NumPy (`np`)

| Phương thức & Cú pháp | Các tham số đầu vào chi tiết | Giá trị trả về | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- | :--- |
| **`np.all(a, axis=None)`** | • `a` *(ndarray boolean)*: Mảng điều kiện logic.<br>• `axis` *(int)*: Trục thực hiện phép logic `AND` (`axis=2`). | Mảng boolean giảm bớt 1 chiều. | Kiểm tra điều kiện cả 3 kênh màu B, G, R đồng thời $\ge 240$ để lọc màu trắng trong `segment_bottle`. |
| **`np.clip(a, a_min, a_max)`** | • `a` *(ndarray)*: Mảng số cần giới hạn.<br>• `a_min` *(số)*: Ngưỡng sàn nhỏ nhất.<br>• `a_max` *(số)*: Ngưỡng trần lớn nhất. | Mảng cùng kích thước, mọi số $< a_{\min}$ bị ép thành $a_{\min}$, $> a_{\max}$ bị ép thành $a_{\max}$. | Kẹp chỉ số bin màu trong hàm `quantize_hsv`: $h\_bin \in [0, 7]$, $s\_bin \in [0, 3]$, $v\_bin \in [0, 3]$ chống tràn chỉ số. |
| **`np.bincount(x, minlength=0)`** | • `x` *(ndarray 1D số nguyên $\ge 0$)*: Mảng chứa các mã số.<br>• `minlength` *(int)*: Chiều dài tối thiểu của mảng kết quả. | Mảng 1D đếm số lần xuất hiện của từng số nguyên từ $0$ đến $\max(x)$. | Đếm tần suất xuất hiện của 128 mã màu trong GCH/RCH và 256 hoa văn trong LBP. |
| **`np.zeros(shape, dtype=float)`** | • `shape` *(tuple)*: Kích thước mảng (ví dụ `(h+2, w+2)` hoặc `128`).<br>• `dtype`: Kiểu dữ liệu (`np.uint8`, `np.float32`). | Mảng mới chứa toàn số 0 với kích thước và kiểu dữ liệu chỉ định. | Khởi tạo ma trận mặt nạ đệm rỗng cho FloodFill và khởi tạo các vector đặc trưng TP, LBP. |
| **`np.zeros_like(a)`** | • `a` *(ndarray)*: Mảng nguyên mẫu. | Mảng mới chứa toàn số 0 có cùng kích thước và kiểu dữ liệu với `a`. | Tạo mặt nạ vùng cắt cho từng dải trong RCH và mặt nạ hợp lệ trong LBP. |
| **`np.ones(shape, dtype=float)`** | • `shape` *(tuple)*: Kích thước ma trận (ví dụ `(3, 3)`).<br>• `dtype`: Kiểu dữ liệu `np.uint8`. | Mảng mới chứa toàn số 1. | Tạo kernel ma trận $3 \times 3$ toàn số 1 cho phép co mặt nạ `cv2.erode` trong LBP. |
| **`np.where(condition)`** | • `condition` *(ndarray boolean)*: Điều kiện cần lọc (ví dụ `mask > 0`). | Tuple các mảng 1D chứa chỉ số tọa độ thỏa mãn điều kiện. | Trích xuất tọa độ $(y, x)$ các điểm thuộc thân chai để tính Bounding Box và đo chiều rộng các lát cắt TP. |
| **`np.argmax(a, axis=None)`** | • `a` *(ndarray)*: Mảng số cần tìm cực trị. | Chỉ số nguyên (index) của phần tử có giá trị lớn nhất đầu tiên. | Tìm nhãn có diện tích lớn nhất `stats[1:, CC_STAT_AREA]` để giữ lại thân chai rượu trong `segment_bottle`. |
| **`np.min(a)` & `np.max(a)`** | • `a` *(ndarray)*: Mảng số cần tìm giá trị nhỏ nhất / lớn nhất. | Giá trị vô hướng (scalar) nhỏ nhất hoặc lớn nhất trong mảng. | Tìm tọa độ cực trị $x_{\min}, y_{\min}, x_{\max}, y_{\max}$ để dựng hộp bao Bounding Box. |
| **`np.mean(a)`** | • `a` *(danh sách hoặc ndarray)*: Tập hợp các số thực. | Giá trị trung bình cộng (float). | Tính chiều rộng trung bình $w_i$ của các hàng pixel trong lát cắt thứ $i$ của đặc trưng dáng chai TP. |
| **`np.minimum(x1, x2)`** | • `x1, x2` *(ndarray hoặc scalar)*: Hai mảng hoặc 1 ma trận và 1 vector. | Mảng mới chứa giá trị nhỏ hơn tại từng vị trí tương ứng (Element-wise min). | Tính phép toán giao biểu đồ $\min(Q_i, D_i)$ trên ma trận CSDL trong `search_engine.py`. |
| **`np.maximum(x1, x2)`** | • `x1, x2` *(ndarray hoặc scalar)*: Hai mảng cần so sánh. | Mảng mới chứa giá trị lớn hơn tại từng vị trí tương ứng (Element-wise max). | Tính mẫu số $\max(Q_i, D_i)$ cho độ đo tương đồng Min-Max Ruzicka của đặc trưng TP. |
| **`np.sum(a, axis=None)`** | • `a` *(ndarray)*: Mảng số cần cộng dồn.<br>• `axis` *(int)*: Trục cần tính tổng (`axis=1` là cộng theo từng hàng ngang). | Mảng tổng cộng dọc theo trục chỉ định. | Tính tổng độ tương đồng giao biểu đồ trên 735 hàng ma trận trong chớp mắt. |
| **`np.array_split(ary, indices_or_sections)`** | • `ary` *(ndarray 1D)*: Dãy chỉ số hàng dọc $y_{\min} \to y_{\max}$.<br>• `indices_or_sections` *(int)*: Số đoạn cần chia (`128`). | Danh sách gồm 128 mảng con biểu diễn 128 lát cắt ngang thân chai. | Chia chiều cao chai rượu thành đúng 128 lát cắt ngang đều đặn trong đặc trưng TP. |
| **`np.argpartition(a, kth)`** | • `a` *(ndarray)*: Mảng điểm số cần lấy Top.<br>• `kth` *(int)*: Vị trí phân hoạch (ví dụ $k=5$). | Mảng các chỉ số sao cho phần tử thứ $k$ nằm đúng vị trí, các phần tử nhỏ hơn nằm bên trái, lớn hơn nằm bên phải. | Tối ưu thuật toán lấy Top 5 kết quả cao nhất mà không cần sắp xếp toàn bộ 735 ảnh trong `search_engine.py`. |
| **`np.argsort(a)`** | • `a` *(ndarray)*: Mảng số cần sắp xếp. | Mảng các chỉ số nguyên (indices) biểu diễn thứ tự tăng dần của các phần tử. | Sắp xếp điểm số tương đồng theo thứ tự giảm dần để hiển thị Top 1, Top 2, Top 3... |
| **`np.ascontiguousarray(a, dtype)`** | • `a` *(ndarray)*: Mảng số thực.<br>• `dtype`: Kiểu số thực 32-bit `np.float32`. | Mảng mới được đảm bảo nằm trên một dải ô nhớ RAM liên tục (C-contiguous). | Chuẩn hóa mảng trước khi gọi `.tobytes()` để lưu trữ vào cột BLOB của SQLite trong `database.py`. |
| **`np.frombuffer(buffer, dtype)`** | • `buffer` *(bytes)*: Chuỗi byte nhị phân đọc từ cột BLOB.<br>• `dtype`: Kiểu dữ liệu cần giải mã (`np.float32`). | Mảng NumPy 1D số thực. | Tái tạo lại vector đặc trưng từ chuỗi nhị phân trong CSDL chỉ mất $1$ micro-giây. |
| **`np.vstack(tup)`** | • `tup` *(danh sách các mảng 1D)*: Danh sách 735 vector. | Ma trận 2D kích thước $(735, N)$. | Xếp chồng 735 vector thành 1 ma trận lớn duy nhất nằm trên RAM để tính toán ma trận siêu tốc. |
| **`np.concatenate(arrays)`** | • `arrays` *(tuple các mảng 1D)*: 3 vector màu của 3 vùng. | Mảng 1D duy nhất ghép nối liên tiếp. | Ghép nối 3 vector 128 chiều của 3 dải Cổ - Thân - Đáy thành vector RCH 384 chiều. |
| **`~` (Toán tử Bitwise NOT)** | • `~array` *(ndarray boolean)*: Mảng logic. | Mảng boolean bị đảo ngược: `True` thành `False`, `False` thành `True`. | Đảo ngược mặt nạ: biến nền ngoài thành nền, thân chai thành đối tượng chai trong `segment_bottle`. |

---

### 10.3. Các phương thức của Cơ sở dữ liệu SQLite (`sqlite3`)

| Phương thức & Cú pháp | Các tham số đầu vào chi tiết | Giá trị trả về | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- | :--- |
| **`sqlite3.connect(database)`** | • `database` *(str)*: Đường dẫn tới file `wine_database.db`. | Đối tượng kết nối `Connection`. | Mở kết nối tới CSDL SQLite trong lớp `WineDatabase`. |
| **`conn.cursor()`** | Không có tham số. | Đối tượng con trỏ `Cursor` để thực thi các câu lệnh SQL. | Dùng để duyệt và thực thi các câu truy vấn cơ sở dữ liệu. |
| **`cursor.execute(sql, parameters)`** | • `sql` *(str)*: Câu lệnh SQL (`CREATE TABLE`, `INSERT`, `SELECT`...).<br>• `parameters` *(tuple)*: Các tham số chống SQL Injection. | Trả về chính con trỏ `Cursor`. | Thực thi các câu lệnh tạo bảng, tạo chỉ mục index, chèn bản ghi và truy vấn dữ liệu. |
| **`cursor.fetchone()`** | Không có tham số. | Một bản ghi `Row` đầu tiên thỏa mãn truy vấn hoặc `None`. | Lấy ID danh mục rượu, kiểm tra xem tên file đã tồn tại hay chưa. |
| **`cursor.fetchall()`** | Không có tham số. | Danh sách tất cả các bản ghi `Row` thỏa mãn câu lệnh `SELECT`. | Nạp toàn bộ metadata và các blob đặc trưng của 735 ảnh trong `load_all_features_matrix`. |
| **`conn.commit()`** | Không có tham số. | Không có. | Ghi nhận vĩnh viễn các thay đổi dữ liệu xuống tệp tin ổ cứng. |

---

### 10.4. Các phương thức của giao diện Streamlit (`st`)

| Phương thức & Cú pháp | Các tham số đầu vào chi tiết | Giá trị trả về | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- | :--- |
| **`st.set_page_config(...)`** | • `page_title` *(str)*: Tiêu đề trang web.<br>• `page_icon` *(str)*: Icon tab trình duyệt (🍷).<br>• `layout` *(str)*: Bố cục hiển thị (`"wide"` - toàn màn hình). | Không có. | Cấu hình giao diện ban đầu cho ứng dụng web trong `app.py`. |
| **`@st.cache_resource`** | Decorator bọc trên đầu hàm nạp CSDL. | Giữ nguyên đối tượng trong RAM máy tính giữa các lần người dùng tải lại trang. | Cache lại đối tượng `WineSearchEngine`, giúp không phải nạp lại CSDL mỗi khi người dùng kéo thanh trượt. |
| **`st.sidebar`** | Cú pháp khối lệnh `with st.sidebar:`. | Vùng chứa giao diện thanh bên trái. | Chứa toàn bộ các thanh trượt chỉnh trọng số, ô chọn Top-K và nút làm mới dữ liệu. |
| **`st.slider(label, min, max, value, step)`** | • `label` *(str)*: Tên nhãn.<br>• `min, max, value, step`: Giá trị nhỏ nhất ($0.0$), lớn nhất ($1.0$), mặc định, bước nhảy ($0.05$). | Số thực `float` do người dùng kéo chọn. | Cho phép người dùng linh hoạt tinh chỉnh trọng số của 4 đặc trưng GCH, RCH, TP, LBP. |
| **`st.selectbox(label, options)`** | • `label` *(str)*: Tiêu đề hộp chọn.<br>• `options` *(list)*: Danh sách các lựa chọn (`['Champagne', 'Port', ...]`). | Phần tử được người dùng bấm chọn. | Hộp thả (dropdown) để người dùng chọn dòng rượu và chọn tên file ảnh mẫu. |
| **`st.file_uploader(label, type)`** | • `label` *(str)*: Nhãn hướng dẫn.<br>• `type` *(list)*: Đuôi file cho phép (`["jpg", "jpeg", "png"]`). | Đối tượng file đã tải lên (hoặc `None`). | Cho phép người dùng tải ảnh chai rượu từ máy tính cá nhân lên hệ thống. |
| **`st.button(label, type)`** | • `label` *(str)*: Chữ in trên nút.<br>• `type` *(str)*: Giao diện (`"primary"` - nút màu đỏ nổi bật). | `True` nếu người dùng vừa nhấp chuột, ngược lại là `False`. | Nút bấm "🚀 BẮT ĐẦU TÌM KIẾM" và nút "🔄 Làm mới CSDL". |
| **`st.spinner(text)`** | Cú pháp khối `with st.spinner("Đang tìm kiếm..."):`. | Hiển thị vòng xoay đang xử lý. | Báo hiệu cho người dùng biết hệ thống đang tính toán tìm kiếm ảnh. |
| **`st.image(image, caption, use_container_width)`** | • `image`: Mảng ảnh NumPy hoặc đối tượng ảnh PIL.<br>• `caption` *(str)*: Chú thích dưới ảnh.<br>• `use_container_width` *(bool)*: Co giãn vừa khít cột. | Không có. | Hiển thị ảnh gốc, mặt nạ nhị phân, ảnh bounding box và danh sách các ảnh kết quả Top 5. |
| **`st.pyplot(fig)`** | • `fig` *(matplotlib Figure)*: Đối tượng đồ thị. | Không có. | Nhúng và hiển thị 4 đồ thị đặc trưng trực quan do Matplotlib vẽ lên trang web. |
| **`st.tabs(tab_list)`** | • `tab_list` *(list)*: Danh sách tên các tab. | Danh sách các đối tượng Tab. | Tạo 3 tab điều hướng: "🔍 Tìm kiếm ảnh", "🗄️ Khám phá CSDL", "📈 Đánh giá hiệu năng". |
| **`st.rerun()`** | Không có tham số. | Làm mới ứng dụng ngay lập tức. | Chạy lại trang web từ đầu khi người dùng bấm nút làm mới CSDL. |

---

### 10.5. Các phương thức vẽ biểu đồ Matplotlib (`plt`)

| Phương thức & Cú pháp | Các tham số đầu vào chi tiết | Giá trị trả về | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- | :--- |
| **`plt.subplots(nrows, ncols, figsize)`** | • `nrows, ncols` *(int)*: Số dòng và cột đồ thị con ($2 \times 2$).<br>• `figsize` *(tuple)*: Kích thước khung hình (`(11, 7)` inches). | Tuple `(fig, axes)` gồm đối tượng khung hình và ma trận 4 trục tọa độ. | Tạo khung lưới $2 \times 2$ để vẽ đồng thời 4 đồ thị đặc trưng trong `plot_feature_visualizations`. |
| **`ax.bar(x, height, color, width)`** | • `x` *(dải 0-127)*: Chỉ số bin màu.<br>• `height` *(ndarray)*: Tần suất giá trị.<br>• `color` *(str)*: Màu cột (`'#e74c3c'` - đỏ). | Đối tượng tập hợp các cột Bar. | Vẽ biểu đồ cột 128 nhóm màu toàn cục GCH (Đồ thị góc trên-trái). |
| **`ax.plot(x, y, label, color, lw)`** | • `x, y` *(ndarray)*: Tọa độ các điểm trên đường cong.<br>• `label` *(str)*: Tên chú giải đường vẽ.<br>• `color, lw`: Màu sắc và độ dày nét vẽ ($1.5$ px). | Đối tượng đường vẽ `Line2D`. | Vẽ 3 đường cong màu sắc cho 3 dải Cổ/Thân/Đáy của RCH và vẽ đường biên dáng chai TP. |
| **`ax.fill_between(x, y1, color, alpha)`** | • `x, y1`: Tọa độ biên trên và trục hoành.<br>• `alpha` *(float)*: Độ trong suốt ($0.3$). | Đối tượng vùng tô màu `PolyCollection`. | Tô bóng vùng diện tích dưới đường cong của đồ thị hoa văn nhãn LBP. |
| **`ax.fill_betweenx(y, x1, x2, color, alpha)`** | • `y`: Tọa độ trục dọc (chiều cao chai).<br>• `x1, x2`: Tọa độ biên trái ($-tp/2$) và biên phải ($tp/2$). | Vùng tô màu đối xứng. | Tô bóng phần ruột thân chai rượu mô phỏng hình dáng chai đối xứng thật trong đồ thị TP. |
| **`ax.invert_yaxis()`** | Không có tham số. | Đảo ngược chiều trục $y$. | Đảo ngược trục thẳng đứng để đỉnh nắp chai ($y=0$) ở trên cùng và đáy chai ($y=1$) ở dưới đáy, khớp với thực tế. |

---

## 11. LỜI KẾT
Toàn bộ mã nguồn trong thư mục `code/` là một chuỗi phối hợp nhịp nhàng:
* **`preprocessor`** làm sạch và định vị chai.
* **`feature_extractor`** đọc hiểu và mã hóa chai thành 4 dãy số.
* **`database`** cất giữ an toàn và nạp nhanh lên bộ nhớ.
* **`search_engine`** tính toán so khớp siêu tốc bằng ma trận.
* **`app`** trình diễn toàn bộ thành quả lên một giao diện web sinh động và dễ sử dụng.
