BỘ 100 ẢNH TRUY VẤN CHO BÀI TOÁN CBIR CHAI RƯỢU
Ngày tạo: 29/11/2026, múi giờ Asia/Bangkok

1. THÀNH PHẦN
- images/internal: 60 ảnh lấy từ kho wine_images, mã Q001–Q060.
- images/external: 40 ảnh sản phẩm mới, mã Q061–Q100.
- source_originals/external: giữ nguyên dữ liệu tệp tải từ trang web cho 40 ảnh được chọn.
- queries.csv: danh mục 100 truy vấn, đường dẫn, nguồn và mã băm.
- audit/image_requirements.csv: kết quả kiểm tra điều kiện ảnh cho 100 truy vấn.
- audit/duplicate_audit.csv: quá trình chọn/loại 61 ảnh ứng viên tải từ trang web.
- audit/external_pair_audit.csv: ảnh gần nhất trong chính 40 ảnh ngoài bộ dữ liệu.
- audit/validation_summary.json: thống kê, tham số kiểm tra và giới hạn của phương pháp.
- audit/visual_review_evidence.zip: gom các bảng ảnh đã dùng để kiểm tra trực quan; kèm mã SHA-256 để đối chiếu.

2. NGUỒN ẢNH
Trang bắt đầu: https://www.thewhiskyexchange.com/wine-and-champagne
Danh sách sản phẩm đã sử dụng:
https://www.thewhiskyexchange.com/c/465/red-wine?sort=ldesc
https://www.thewhiskyexchange.com/c/1094/white-wine?sort=ldesc
https://www.thewhiskyexchange.com/c/1093/rose-wine?sort=ldesc
Mỗi ảnh ngoài có product_url và image_url riêng trong queries.csv.

Đã tải 61 ứng viên: 24 vang đỏ, 22 vang trắng và 15 vang hồng.
Chọn 40 ảnh: 18 vang đỏ, 17 vang trắng và 5 vang hồng.
Loại bảo thủ 8 ảnh có cùng tên tài nguyên với kho gốc, trong đó 2 ảnh trùng hoàn toàn mã băm tệp.
Giữ dự phòng 8 biến thể khác niên vụ/phiên bản có thiết kế rất sát ảnh cũ. Những ảnh này không được khẳng định là bản sao hoàn toàn.
Còn 5 ảnh mới hợp lệ được giữ dự phòng sau khi đã chọn đủ 40 ảnh.

3. CHỌN 60 ẢNH NỘI BỘ
Chọn không hoàn lại 12 ảnh trong mỗi thư mục gốc bằng numpy.default_rng, seed 20261129.
Mục đích chia theo thư mục là bao phủ bộ sưu tập; loại rượu KHÔNG được dùng làm nhãn tương đồng.
Đã xem trực quan cả 60 ảnh sau khi chọn.
Các bản sao của cùng tệp tại thư mục gốc và thư mục con được tính là một ảnh trong tập tham chiếu 735 ảnh.

4. KIỂM TRA TRÙNG ẢNH
So sánh từng ảnh ngoài với toàn bộ 735 ảnh phân biệt theo nội dung tệp trong kho gốc.
- Tên tài nguyên nguồn.
- SHA-256 của dữ liệu tệp nguồn.
- SHA-256 của pixel RGB sau giải mã.
- pHash dựa trên DCT: 63 bit thay đổi, dùng làm tín hiệu sàng lọc.
- Sai khác tuyệt đối trung bình RGB trên toàn khung và vùng bao đối tượng, thang 0–255.
- Kiểm tra trực quan toàn bộ 53 ứng viên chưa bị loại theo tên nguồn, cạnh hai ảnh gần nhất theo phép sàng lọc.
- Kiểm tra trùng trong nhóm 40 ảnh ngoài và xem lại các cặp gần nhất.

Kết quả: 40 ảnh ngoài được chọn không có bản trùng mã băm tệp hoặc pixel giải mã với kho gốc; không trùng nhau theo các kiểm tra này. Không phát hiện cùng một ảnh trong các cặp gần đã rà soát trực quan.
Lưu ý phương pháp: pHash có thể rất gần đối với hai chai khác nhau có cùng dáng. Không dùng ngưỡng pHash đơn lẻ để kết luận trùng. Rà soát trực quan tập trung vào các ảnh gần nhất đã truy xuất, không phải chấm thủ công toàn bộ 40 × 735 cặp. Đây là hồ sơ kiểm tra trùng, không phải bộ điểm tương đồng 0–3.

5. KIỂM TRA ĐIỀU KIỆN ẢNH
Tất cả 100 ảnh truy vấn đã được mở lại để kiểm tra định dạng JPEG thật, RGB, kích thước 480 × 640.
Rà soát trực quan: một chai, chai thẳng đứng, chụp từ phía trước, nhãn hướng về máy ảnh, thấy trọn nắp và đáy, nền trắng, đối tượng ở giữa.
Tỷ lệ chiều cao vùng đối tượng ước lượng của 40 ảnh mới nằm trong khoảng 0,81875–0,879687 chiều cao khung. Kho gốc có phân vị 5%–95% khoảng 0,832812–0,922344, nên các ảnh mới có mức chiếm khung tương đồng.
Vùng bao dùng cho kiểm tra hình học được ước lượng từ pixel có ít nhất một kênh dưới 235, không phải mặt nạ chuẩn được gán nhãn thủ công.
Người thực hiện rà soát: Codex bằng quan sát ảnh. Không mô tả đây là kết quả của hai người chấm độc lập.

6. ĐỊNH DẠNG VÀ ĐƯỜNG DẪN
CSV dùng UTF-8 có BOM và dấu phẩy, có thể đọc bằng encoding utf-8-sig.
query_path và raw_original_path tính từ thư mục query_dataset_100.
gallery_source_path tính từ gốc dự án BTL-CSDLDPT.
Ảnh nội bộ giữ nguyên dữ liệu JPEG của kho gốc. Ảnh ngoài được chuyển từ tệp gốc sang JPEG quality=95, subsampling=0; không đổi bố cục hay tỷ lệ, vì mọi nguồn đã có kích thước 480 × 640. Tệp nguồn vẫn được giữ nguyên tại source_originals/external.
source_sha256 nhận diện tệp nguồn trước chuyển định dạng. query_sha256 nhận diện tệp dùng để truy vấn. Hai mã này có thể khác nhau ở ảnh ngoài.

7. DÙNG CHO THỰC NGHIỆM
Chưa gán tập phát triển/kiểm tra; cần chốt cách chia trước khi chọn tham số.
Chưa chấm điểm tương đồng 0–3 cho các cặp ảnh. Khi tiến hành chấm toàn bộ và loại ảnh tự khớp, số cặp dự kiến là 60 × 734 + 40 × 735 = 73.440.
Với Q001–Q060, dùng gallery_source_path hoặc source_sha256 để xác định ảnh nguồn cần loại khỏi kết quả. Không chỉ dựa vào tên tệp Qxxx đã đổi.
Không nạp 40 ảnh ngoài vào CSDL 735 ảnh ứng viên nếu mục tiêu là kiểm tra truy vấn ngoài bộ dữ liệu.
Các trường MAE/pHash trong hồ sơ kiểm tra trùng không phải điểm tham chiếu tương đồng để tối ưu hệ thống.

CẬP NHẬT DỌN DỮ LIỆU 29/11/2026
Đã gom bảng ảnh xem trước vào visual_review_evidence.zip. Các CSV kiểm tra và 40 tệp nguồn được giữ nguyên.
Kho wine_images còn 735 ảnh duy nhất trong các thư mục con; 735 bản sao byte ở root đã được loại bỏ sau khi đối chiếu đường dẫn CSDL.
Bảng điểm AI cho 73.440 cặp đặt riêng tại ../configuration_study/data/relevance.csv. Xem ../configuration_study/results/summary_vi.txt để hiểu giới hạn của nhãn AI.
