"""
Script khởi tạo và nạp dữ liệu vào Cơ sở dữ liệu đặc trưng ảnh chai rượu
(Build Wine CBIR Database)

Quá trình thực hiện:
1. Quét toàn bộ 735 ảnh trong các thư mục danh mục của 'wine_images/'
   (Champagne, Port, Sherry, Spark, White wine).
2. Với mỗi ảnh:
   - Thực hiện tiền xử lý (tách nền, tạo mặt nạ nhị phân, bounding box, 3 dải phân vùng).
   - Trích xuất 4 bộ đặc trưng: GCH (128d), RCH (384d), TP (128d), LBP (256d).
   - Lưu trữ metadata và các vector đặc trưng vào CSDL SQLite 'wine_database.db'.
3. In báo cáo thống kê hoàn tất.
"""

import os
import glob
import time
import sys
import cv2

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from database import WineDatabase
from feature_extractor import extract_all_features


def build_database(images_root_dir=None, db_path=None):
    print("=" * 70)
    print("  HỆ THỐNG CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN - TÌM KIẾM ẢNH CHAI RƯỢU")
    print("  Khởi tạo CSDL & Trích xuất 4 bộ đặc trưng (GCH, RCH, TP, LBP)")
    print("=" * 70)
    
    # Chuẩn hóa đường dẫn CSDL và thư mục ảnh
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if db_path is None:
        db_path = os.path.join(base_dir, "wine_database.db")
        
    if images_root_dir is None:
        candidate_dirs = [
            os.path.join(base_dir, "..", "wine_images"),
            os.path.join(base_dir, "wine_images"),
            "wine_images"
        ]
        for cd in candidate_dirs:
            if os.path.exists(cd):
                images_root_dir = cd
                break
        if images_root_dir is None:
            raise FileNotFoundError("Không tìm thấy thư mục wine_images")
            
    print(f"[*] Thư mục ảnh nguồn: {os.path.abspath(images_root_dir)}")
    print(f"[*] Đường dẫn file CSDL: {os.path.abspath(db_path)}")
    
    # Khởi tạo CSDL
    db = WineDatabase(db_path)
    
    categories = ['Champagne', 'Port', 'Sherry', 'Spark', 'White wine']
    total_processed = 0
    t_start = time.time()
    
    for category in categories:
        cat_dir = os.path.join(images_root_dir, category)
        if not os.path.exists(cat_dir):
            print(f"[!] Cảnh báo: Không tìm thấy thư mục '{category}' tại {cat_dir}")
            continue
            
        img_paths = sorted(glob.glob(os.path.join(cat_dir, "*.[jJ][pP][gG]")) + 
                           glob.glob(os.path.join(cat_dir, "*.[pP][nN][gG]")))
        
        print(f"\n--> Bắt đầu xử lý danh mục '{category}': {len(img_paths)} ảnh")
        cat_start_time = time.time()
        
        for idx, img_path in enumerate(img_paths, 1):
            filename = os.path.basename(img_path)
            rel_path = os.path.relpath(img_path, start=".")
            
            try:
                # Đọc ảnh và trích xuất toàn bộ đặc trưng
                img_bgr = cv2.imread(img_path)
                if img_bgr is None:
                    print(f"    [X] Lỗi đọc ảnh: {filename}")
                    continue
                    
                h, w = img_bgr.shape[:2]
                feat_dict = extract_all_features(img_bgr)
                
                # Lưu vào CSDL SQLite
                db.insert_image_record(
                    category_name=category,
                    filename=filename,
                    filepath=rel_path,
                    width=w,
                    height=h,
                    bbox=feat_dict['prep']['bbox'],
                    bottle_pixels=feat_dict['bottle_pixels'],
                    gch=feat_dict['gch'],
                    rch=feat_dict['rch'],
                    tp=feat_dict['tp'],
                    lbp=feat_dict['lbp']
                )
                
                total_processed += 1
                if idx % 50 == 0 or idx == len(img_paths):
                    print(f"    Đã nạp {idx}/{len(img_paths)} ảnh ({filename})")
                    
            except Exception as e:
                print(f"    [X] Lỗi khi xử lý ảnh {filename}: {e}")
                
        cat_duration = time.time() - cat_start_time
        print(f"    Hoàn tất '{category}' trong {cat_duration:.2f}s")
        
    total_duration = time.time() - t_start
    print("\n" + "=" * 70)
    print(f"  HOÀN THÀNH NẠP CSDL TRONG {total_duration:.2f} GIÂY")
    print(f"  Tổng số ảnh đã trích xuất & lưu trữ: {total_processed} ảnh")
    avg_speed = (total_duration / total_processed * 1000) if total_processed > 0 else 0
    print(f"  Tốc độ xử lý trung bình: {avg_speed:.2f} ms / ảnh")
    print("=" * 70)
    
    # In thống kê từ CSDL
    stats = db.get_statistics()
    print("\n[+] THỐNG KÊ DỮ LIỆU TRONG CSDL:")
    print(f"    Tổng số ảnh: {stats['total_images']}")
    print(f"    Tổng số bản ghi đặc trưng: {stats['total_features']}")
    print("    Chi tiết theo danh mục:")
    for row in stats['category_counts']:
        print(f"      - {row['category']:<15}: {row['count']} ảnh")
    print("=" * 70)


if __name__ == "__main__":
    build_database()
