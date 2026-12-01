"""
Module tiền xử lý ảnh chai rượu (Image Preprocessing)
Thực hiện các bước:
1. Tách đối tượng chai rượu ra khỏi nền trắng bằng thuật toán FloodFill và phân đoạn hình thái học.
2. Tạo mặt nạ nhị phân M(x, y).
3. Xác định hình chữ nhật bao quanh đối tượng (Bounding Box B).
4. Phân chia chiều cao đối tượng thành 3 vùng ngang (Vùng 1: cổ/nắp, Vùng 2: thân/nhãn, Vùng 3: đáy).
"""

import cv2
import numpy as np


def segment_bottle(img_bgr, white_threshold=240):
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
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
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
        return bottle_mask, (0, 0, w - 1, h - 1)
        
    ymin, ymax = int(np.min(ys)), int(np.max(ys))
    xmin, xmax = int(np.min(xs)), int(np.max(xs))
    
    return bottle_mask, (xmin, ymin, xmax, ymax)


def get_bottle_regions(bbox):
    """
    Chia Bounding Box của chai rượu thành 3 dải ngang theo chiều cao:
    - Vùng 1 (Trên): Nắp, cổ chai và một phần vai chai.
    - Vùng 2 (Giữa): Vai và thân chai, vị trí chứa nhãn chính.
    - Vùng 3 (Dưới): Thân dưới và đáy chai.
    
    Args:
        bbox: (xmin, ymin, xmax, ymax)
        
    Returns:
        dict chứa các ranh giới:
            ymin, ymax, xmin, xmax, hb, wb, y1, y2
    """
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    wb = xmax - xmin + 1
    
    # Ranh giới chia 3 dải
    y1 = ymin + hb // 3
    y2 = ymin + (2 * hb) // 3
    
    return {
        'xmin': xmin,
        'ymin': ymin,
        'xmax': xmax,
        'ymax': ymax,
        'hb': hb,
        'wb': wb,
        'y1': y1,
        'y2': y2
    }


def preprocess_image(img_input):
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
    if isinstance(img_input, str):
        img_bgr = cv2.imread(img_input)
        if img_bgr is None:
            raise FileNotFoundError(f"Không thể đọc ảnh từ đường dẫn: {img_input}")
    elif isinstance(img_input, np.ndarray):
        img_bgr = img_input.copy()
    else:
        raise TypeError("img_input phải là đường dẫn file hoặc mảng NumPy BGR.")
        
    mask, bbox = segment_bottle(img_bgr)
    regions = get_bottle_regions(bbox)
    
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

