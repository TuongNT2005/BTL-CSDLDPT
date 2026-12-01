"""
Module trích xuất đặc trưng hình ảnh chai rượu (Feature Extraction)
Triển khai đúng 4 bộ đặc trưng đã được nhóm đề xuất và phân tích trong Phần 2 của Báo cáo:
1. GCH (Global Color Histogram) - Biểu đồ màu toàn cục trong không gian màu HSV (128 chiều).
2. RCH (Regional Color Histogram) - Biểu đồ màu theo 3 vùng chiều cao trong không gian HSV (384 chiều).
3. TP (Thickness Profile) - Biên dạng chiều rộng chai qua 128 lát cắt ngang (128 chiều).
4. LBP (Local Binary Pattern) - Kết cấu cục bộ của 2 vùng thân dưới chai (256 chiều).
"""

import cv2
import numpy as np
from preprocessor import preprocess_image


def quantize_hsv(hsv_img):
    """
    Lượng tử hóa ảnh HSV theo cấu hình:
    - H: 8 bin (khoảng [0, 180) trong OpenCV chia cho 22.5)
    - S: 4 bin (khoảng [0, 256) chia cho 64)
    - V: 4 bin (khoảng [0, 256) chia cho 64)
    
    Tổng số nhóm màu: 8 x 4 x 4 = 128 nhóm (chỉ số từ 0 đến 127).
    """
    h_channel = hsv_img[:, :, 0].astype(np.int32)
    s_channel = hsv_img[:, :, 1].astype(np.int32)
    v_channel = hsv_img[:, :, 2].astype(np.int32)
    
    h_bin = np.clip(h_channel * 8 // 180, 0, 7)
    s_bin = np.clip(s_channel * 4 // 256, 0, 3)
    v_bin = np.clip(v_channel * 4 // 256, 0, 3)
    
    color_bins = h_bin * 16 + s_bin * 4 + v_bin
    return color_bins


def extract_gch(hsv_img, mask):
    """
    2.3. Đặc trưng biểu đồ màu toàn cục - Global Color Histogram (GCH)
    - Không gian màu: HSV
    - Cấu hình: H: 8 bin, S: 4 bin, V: 4 bin -> 128 chiều
    - Chỉ tính trên tập pixel Omega thuộc đối tượng chai rượu (mask > 0)
    - Chuẩn hóa: chia cho tổng số pixel thuộc đối tượng |Omega|
    
    Returns:
        Vector NumPy float32 kích thước (128,) có tổng bằng 1.0
    """
    color_bins = quantize_hsv(hsv_img)
    bottle_pixels = color_bins[mask > 0]
    
    hist = np.bincount(bottle_pixels, minlength=128).astype(np.float32)
    total_pixels = len(bottle_pixels)
    if total_pixels > 0:
        hist /= total_pixels
        
    return hist


def extract_rch(hsv_img, mask, bbox):
    """
    2.4. Đặc trưng biểu đồ màu theo vùng - Regional Color Histogram (RCH)
    - Chia vùng bao Bounding Box của chai thành 3 dải ngang:
        + Vùng 1: ymin -> y1 (Cổ, nắp, vai trên)
        + Vùng 2: y1 -> y2 (Vai, thân, nhãn chính)
        + Vùng 3: y2 -> ymax (Thân dưới, đáy chai)
    - Mỗi vùng trích xuất histogram HSV 128 chiều và chuẩn hóa riêng theo số pixel chai của vùng đó.
    - Ghép nối 3 histogram: 128 x 3 = 384 chiều.
    
    Returns:
        Vector NumPy float32 kích thước (384,)
    """
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    y1 = ymin + hb // 3
    y2 = ymin + (2 * hb) // 3
    
    color_bins = quantize_hsv(hsv_img)
    rch_parts = []
    
    regions_range = [
        (ymin, y1),
        (y1, y2),
        (y2, ymax + 1)
    ]
    
    for y_start, y_end in regions_range:
        region_mask = np.zeros_like(mask)
        region_mask[y_start:y_end, :] = mask[y_start:y_end, :]
        
        region_pixels = color_bins[region_mask > 0]
        hist = np.bincount(region_pixels, minlength=128).astype(np.float32)
        n_pixels = len(region_pixels)
        if n_pixels > 0:
            hist /= n_pixels
        rch_parts.append(hist)
        
    return np.concatenate(rch_parts)


def extract_tp(mask, bbox, num_slices=128):
    """
    2.5. Đặc trưng biên dạng chiều rộng chai - Thickness Profile (TP)
    - Chia chiều cao Bounding Box Hb thành 128 lát cắt ngang liên tiếp.
    - Tại mỗi lát cắt i, tính chiều rộng w(y) = xR(y) - xL(y) + 1 cho các hàng và lấy giá trị trung bình w_i.
    - Chuẩn hóa: t_i = w_i / Hb.
    - Vector TP gồm 128 giá trị biểu diễn đường cong và dáng chai từ nắp đến đáy.
    
    Returns:
        Vector NumPy float32 kích thước (128,)
    """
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


def extract_lbp(gray_img, mask, bbox):
    """
    2.6. Đặc trưng kết cấu cục bộ - Local Binary Pattern (LBP)
    - Áp dụng trên 2 vùng dưới cùng (từ y1 đến ymax) - nơi chứa nhãn chai và hoa văn.
    - Bán kính R = 1, 8 điểm lân cận theo chiều kim đồng hồ bắt đầu từ p_{x-1, y-1}:
        (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)
    - So sánh với tâm: lân cận >= tâm -> 1, ngược lại -> 0.
    - Ghép 8 bit thành số 0..255.
    - Thống kê biểu đồ tần suất 256 chiều trên các pixel thuộc đối tượng ở 2 vùng dưới.
    - Chuẩn hóa chia cho tổng số pixel hợp lệ.
    
    Returns:
        Vector NumPy float32 kích thước (256,) có tổng bằng 1.0
    """
    h, w = gray_img.shape
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    y1 = ymin + hb // 3
    
    gray_int = gray_img.astype(np.int32)
    
    # 8 hướng lân cận theo chiều kim đồng hồ từ góc trên-trái (dy, dx):
    # p_{x-1, y-1} -> dy=-1, dx=-1
    # p_{x, y-1}   -> dy=-1, dx=0
    # p_{x+1, y-1} -> dy=-1, dx=1
    # p_{x+1, y}   -> dy=0,  dx=1
    # p_{x+1, y+1} -> dy=1,  dx=1
    # p_{x, y+1}   -> dy=1,  dx=0
    # p_{x-1, y+1} -> dy=1,  dx=-1
    # p_{x-1, y}   -> dy=0,  dx=-1
    shifts = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1),
        (1, 1), (1, 0), (1, -1),
        (0, -1)
    ]
    
    # Tính mã LBP cho toàn bộ vùng nội vi
    lbp_map = np.zeros((h, w), dtype=np.int32)
    center = gray_int[1:h-1, 1:w-1]
    
    code = np.zeros(center.shape, dtype=np.int32)
    for bit_idx, (dy, dx) in enumerate(shifts):
        neighbor = gray_int[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        code |= ((neighbor >= center).astype(np.int32) << (7 - bit_idx))
        
    lbp_map[1:h-1, 1:w-1] = code
    
    # Tạo mặt nạ vùng trích xuất:
    # 1. Co mặt nạ 1 pixel bằng kernel 3x3 để đảm bảo cả tâm và toàn bộ 8 điểm lân cận
    #    đều thuộc chai rượu, tránh đọc nhầm nền trắng bên ngoài biên chai làm nhiễm LBP.
    kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
    eroded_mask = cv2.erode((mask > 0).astype(np.uint8), kernel_3x3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    
    # 2. Giao với 2 vùng dưới cùng (y >= y1 và y <= ymax)
    target_mask = np.zeros_like(eroded_mask)
    target_mask[y1 : ymax + 1, :] = eroded_mask[y1 : ymax + 1, :]
    
    # 3. Loại bỏ hàng/cột viền ngoài cùng của ảnh (tránh truy cập ngoài phạm vi lbp_map)
    target_mask[0, :] = 0
    target_mask[-1, :] = 0
    target_mask[:, 0] = 0
    target_mask[:, -1] = 0
    
    valid_lbp_pixels = lbp_map[target_mask > 0]
    total_valid = len(valid_lbp_pixels)
    if total_valid > 0:
        hist = np.bincount(valid_lbp_pixels, minlength=256).astype(np.float32)
        hist /= total_valid
    else:
        # Xử lý trường hợp đặc biệt không có pixel hợp lệ: trả vector 256 chiều hữu hạn
        hist = np.zeros(256, dtype=np.float32)
        
    return hist


def extract_all_features(img_input):
    """
    Trích xuất toàn bộ 4 bộ đặc trưng của một ảnh chai rượu:
    - GCH (128d)
    - RCH (384d)
    - TP (128d)
    - LBP (256d)
    
    Returns:
        dict gồm:
            'prep': dict tiền xử lý (mask, bbox, regions, image_bgr, hsv, gray)
            'gch': vector float32 (128,)
            'rch': vector float32 (384,)
            'tp': vector float32 (128,)
            'lbp': vector float32 (256,)
            'bottle_pixels': int (số lượng pixel của chai rượu)
    """
    prep = preprocess_image(img_input)
    mask = prep['mask']
    bbox = prep['bbox']
    hsv_img = prep['image_hsv']
    gray_img = prep['image_gray']
    
    gch = extract_gch(hsv_img, mask)
    rch = extract_rch(hsv_img, mask, bbox)
    tp = extract_tp(mask, bbox, num_slices=128)
    lbp = extract_lbp(gray_img, mask, bbox)
    
    bottle_pixels = int(np.sum(mask > 0))
    
    return {
        'prep': prep,
        'gch': gch,
        'rch': rch,
        'tp': tp,
        'lbp': lbp,
        'bottle_pixels': bottle_pixels
    }

