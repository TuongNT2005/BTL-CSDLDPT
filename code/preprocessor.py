"""
Module tiền xử lý ảnh chai rượu (Image Preprocessing)
Thực hiện các bước:
1. Tách đối tượng chai rượu ra khỏi nền trắng bằng thuật toán FloodFill và phân đoạn hình thái học.
2. Tạo mặt nạ nhị phân M(x, y).
3. Xác định hình chữ nhật bao quanh đối tượng (Bounding Box B).
4. Phân chia chiều cao đối tượng thành các vùng ngang theo cấu hình.
"""

import cv2
import numpy as np
from pathlib import Path
from cbir_config import load_config


def segment_bottle(img_bgr, white_threshold=240, close_kernel=7):
    """
    Phân đoạn đối tượng chai rượu trên nền trắng:
    - Tìm vùng nền trắng liên thông với 4 biên ngoài bằng FloodFill.
    - Điền đầy bên trong chai (kể cả nhãn trắng) bằng thuật toán hình thái học và Connected Components.
    
    Args:
        img_bgr: Ảnh đầu vào định dạng BGR (OpenCV)
        white_threshold: Ngưỡng độ sáng xác định màu trắng của nền (mặc định 240)
        
    Returns:
        bottle_mask: Mặt nạ nhị phân uint8 (1: pixel thuộc chai, 0: pixel thuộc nền)
        bbox: Tuple (xmin, ymin, xmax, ymax) của bounding box bao quanh chai
    """
    h, w = img_bgr.shape[:2]
    
    # 1. Xác định các pixel có màu trắng (cả 3 kênh B, G, R >= white_threshold)
    is_white = np.all(img_bgr >= white_threshold, axis=2).astype(np.uint8) * 255
    
    # 2. Lan truyền (FloodFill) từ các đường biên ảnh để đánh dấu toàn bộ nền trắng bên ngoài
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    bg_flood = is_white.copy()
    
    seed_points = [
        (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
        (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)
    ]
    for sx, sy in seed_points:
        if bg_flood[sy, sx] == 255:
            cv2.floodFill(bg_flood, flood_mask, (sx, sy), 128)
            
    # Phần nền bên ngoài được đánh dấu giá trị 128
    is_external_bg = (bg_flood == 128)
    bottle_mask = (~is_external_bg).astype(np.uint8)
    
    # 3. Phép đóng hình thái học (Morphological Close) để hàn các khe nhỏ hoặc viền phản xạ
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    bottle_mask = cv2.morphologyEx(bottle_mask, cv2.MORPH_CLOSE, kernel)
    
    # 4. Giữ lại thành phần liên thông lớn nhất (loại bỏ nhiễu nhỏ bên ngoài nếu có)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bottle_mask)
    if num_labels > 1:
        # label 0 là nền đen, nhãn 1..(num_labels-1) là các đối tượng
        max_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bottle_mask = (labels == max_label).astype(np.uint8)
    
    # 5. Xác định tọa độ Bounding Box B = (xmin, ymin, xmax, ymax)
    ys, xs = np.where(bottle_mask > 0)
    if len(ys) == 0:
        raise ValueError('Không tìm được chai trên nền ảnh. Hãy kiểm tra ảnh hoặc tham số tiền xử lý.')
    if bottle_mask.mean() > .95:
        raise ValueError('Mặt nạ chiếm gần toàn bộ ảnh; hãy kiểm tra nền trắng hoặc ngưỡng phân đoạn.')
        
    ymin, ymax = int(np.min(ys)), int(np.max(ys))
    xmin, xmax = int(np.min(xs)), int(np.max(xs))
    
    return bottle_mask, (xmin, ymin, xmax, ymax)


def get_bottle_regions(bbox, region_count=None):
    """Chia chiều cao chai thành các khoảng [start, stop) theo cấu hình."""
    if region_count is None:
        region_count = load_config()['features']['rch']['regions']
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    wb = xmax - xmin + 1
    if region_count > hb:
        raise ValueError('Số vùng RCH lớn hơn chiều cao chai.')
    
    boundaries = [ymin + i * hb // region_count for i in range(region_count + 1)]
    
    return {
        'xmin': xmin,
        'ymin': ymin,
        'xmax': xmax,
        'ymax': ymax,
        'hb': hb,
        'wb': wb,
        'boundaries': boundaries,
        'ranges': list(zip(boundaries[:-1], boundaries[1:])),
        'count': region_count,
    }


def preprocess_image(img_input, config=None):
    """
    Hàm tiền xử lý toàn diện cho một ảnh chai rượu:
    - Đọc ảnh (nếu truyền vào đường dẫn chuỗi) hoặc nhận mảng BGR.
    - Tạo mặt nạ đối tượng M và Bounding Box B.
    - Chuyển sang không gian màu HSV và ảnh mức xám Grayscale.
    
    Returns:
        dict gồm:
            'image_bgr': ảnh màu BGR
            'image_hsv': ảnh HSV
            'image_gray': ảnh xám
            'mask': mặt nạ nhị phân uint8
            'bbox': tuple (xmin, ymin, xmax, ymax)
            'regions': dict thông tin phân vùng chiều cao
    """
    if isinstance(img_input, (str, Path)):
        img_bgr = cv2.imdecode(np.frombuffer(Path(img_input).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Không thể đọc ảnh từ đường dẫn: {img_input}")
    elif isinstance(img_input, np.ndarray):
        img_bgr = img_input.copy()
    else:
        raise TypeError("img_input phải là đường dẫn file hoặc mảng NumPy BGR.")
        
    config = load_config() if config is None else config
    prep = config['preprocessing']
    mask, bbox = segment_bottle(img_bgr, prep['white_threshold'], prep['close_kernel'])
    regions = get_bottle_regions(bbox, config['features']['rch']['regions'])
    
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    return {
        'image_bgr': img_bgr,
        'image_hsv': img_hsv,
        'image_gray': img_gray,
        'mask': mask,
        'bbox': bbox,
        'regions': regions
    }

