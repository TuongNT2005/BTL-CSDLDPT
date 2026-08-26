# Đề tài và yêu cầu

## Đề tài
Xây dựng hệ CSDL lưu trữ và tìm kiếm ảnh chai rượu.

## Yêu cầu

1. Xây dựng/sưu tầm một bộ dữ liệu ảnh gồm ít nhất 500 files ảnh về các chai rượu. Các ảnh được lưu trữ với cùng kích thước, mỗi ảnh gồm 1 chai rượu nằm giữa ảnh. Các chai rượu được chụp ngang. Vật trong ảnh có tỉ lệ khung hình tương đồng nhau giữa các ảnh (Sinh viên tùy chọn định dạng ảnh). Hãy mô tả đặc điểm giống và khác nhau của các chai rượu trong các ảnh thu thập được.

2. Hãy xây dựng một hoặc vài bộ đặc trưng để nhận diện các chai rượu từ bộ dữ liệu đã thu thập. Các bộ thuộc tính phải bao gồm các đặc trưng giúp tìm sự tương đồng và tìm sự khác biệt giữa các chai rượu trong các ảnh. Hãy trình bày cụ thể về từng loại đặc trưng này cùng giá trị thông tin của các đặc trưng được sử dụng.

3. Triển khai các thuật toán/công cụ trích rút các đặc trưng đã được xác định trong bước. 

4. Hãy xây dựng hệ CSDL để quản trị các đặc trưng của tất cả ảnh đã có.

5. Triển khai hệ thống tìm kiếm ảnh tương đồng với đầu vào là một ảnh mới về một chai rượu nào đó, đầu ra là 5 ảnh giống nhất, xếp thứ tự giảm dần về độ tương đồng nội dung với ảnh đầu vào.

    - Trình bày sơ đồ khối của hệ thống, chức năng của từng khối/module của hệ thống cùng các dữ liệu vào/ra cho từng khối. Mô tả quy trình thực hiện yêu cầu của đề bài.

    - Hãy minh họa các kết quả trung gian (các giá trị đặc trưng, tính toán độ tương đồng) của quá trình truy vấn ảnh.

    - Đánh giá các kết quả đã đạt được.

6. Demo hệ thống.

# Cấu trúc dự án

## Folder wine_images
    
Là folder chứa toàn bộ bộ ảnh chai rượu. Gồm có 5 folder con, mỗi folder chứa ảnh của các chai rượu cùng thuộc 1 loại rượu gồm có:

- Champagne

- Port

- Serry

- Spark

- White wine

## Folder tools_experiment
    
Là folder chứa source code của một số thuật toán được sử dụng trong dự án, mục đích là chạy thử nghiệm các thuật toán với bộ ảnh có sẵn để hiểu cách hoạt động và visualize kết quả của các thuật toán đó. Các thuật toán gồm:

- HOG

# Yêu cầu 1
Nội dung viết tại đây
# Yêu cầu 2
Nội dung viết tại đây
# Yêu cầu 3
Nội dung viết tại đây
# Yêu cầu 4
Nội dung viết tại đây
# Yêu cầu 5
Nội dung viết tại đây
# Yêu cầu 6
Nội dung viết tại đây

# Chi tiết các tool

## HOG - File hog_test.py

Là chương trình Python cho phép tải hình ảnh lên và áp dụng HOG lên hình đó rồi trả về kết quả

### Cài đặt:
- Mở **hog_test.py**
- Mở terminal và chạy lệnh sau để tải các thư viện cần thiết
    ```Bash
        pip install streamlit scikit-image opencv-python
    ```

### Sử dụng:

- Mở **hog_test.py**
- Mở terminal và chạy lệnh
    ```Bash
        python -m streamlit run hog_test.py
    ```
- Bạn sẽ được điều hướng tới website, sau đó hãy tải ảnh và kết quả sẽ hiện thị trên màn hình