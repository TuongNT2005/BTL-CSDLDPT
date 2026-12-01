"""
Module trích xuất đặc trưng hình ảnh chai rượu (Feature Extraction)
Triển khai đúng 4 bộ đặc trưng đã được nhóm đề xuất và phân tích trong Phần 2 của Báo cáo:
1. GCH (Global Color Histogram) - Biểu đồ màu toàn cục trong không gian HSV.
2. RCH (Regional Color Histogram) - Histogram HSV chuẩn hóa riêng từng vùng.
3. TP (Thickness Profile) - Biên dạng chiều rộng qua các lát cắt.
4. LBP (Local Binary Pattern) - Kết cấu của phần dưới chai, 256 chiều.
Tham số và số chiều lấy từ config.json.
"""

import cv2
import numpy as np
from preprocessor import preprocess_image
from cbir_config import load_config, feature_signature
import math


def quantize_hsv(hsv_img, bins):
    """Đưa HSV về các bin được truyền vào; H thuộc [0,180), S/V thuộc [0,256)."""
    h_channel = hsv_img[:, :, 0].astype(np.int32)
    s_channel = hsv_img[:, :, 1].astype(np.int32)
    v_channel = hsv_img[:, :, 2].astype(np.int32)
    
    h_bins, s_bins, v_bins = bins
    h_bin = np.clip(h_channel * h_bins // 180, 0, h_bins - 1)
    s_bin = np.clip(s_channel * s_bins // 256, 0, s_bins - 1)
    v_bin = np.clip(v_channel * v_bins // 256, 0, v_bins - 1)
    
    color_bins = h_bin * (s_bins * v_bins) + s_bin * v_bins + v_bin
    return color_bins


def extract_gch(hsv_img, mask, bins=None):
    """Histogram màu của pixel trong chai; số chiều = H×S×V, tổng bằng 1."""
    bins = load_config()['features']['gch']['hsv_bins'] if bins is None else bins
    color_bins = quantize_hsv(hsv_img, bins)
    bottle_pixels = color_bins[mask > 0]
    
    hist = np.bincount(bottle_pixels, minlength=math.prod(bins)).astype(np.float32)
    total_pixels = len(bottle_pixels)
    if total_pixels > 0:
        hist /= total_pixels
        
    return hist


def extract_rch(hsv_img, mask, bbox, bins=None, region_count=None):
    """GCH và RCH có số bin độc lập; mỗi vùng RCH được chuẩn hóa riêng."""
    if bins is None or region_count is None:
        parameters = load_config()['features']['rch']
        bins = parameters['hsv_bins'] if bins is None else bins
        region_count = parameters['regions'] if region_count is None else region_count
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    
    color_bins = quantize_hsv(hsv_img, bins)
    rch_parts = []
    
    if region_count > hb:
        raise ValueError('Số vùng RCH lớn hơn chiều cao chai.')
    boundaries = [ymin + i * hb // region_count for i in range(region_count + 1)]
    regions_range = zip(boundaries[:-1], boundaries[1:])
    
    for y_start, y_end in regions_range:
        region_mask = np.zeros_like(mask)
        region_mask[y_start:y_end, :] = mask[y_start:y_end, :]
        
        region_pixels = color_bins[region_mask > 0]
        hist = np.bincount(region_pixels, minlength=math.prod(bins)).astype(np.float32)
        n_pixels = len(region_pixels)
        if n_pixels > 0:
            hist /= n_pixels
        rch_parts.append(hist)
        
    return np.concatenate(rch_parts)


def extract_tp(mask, bbox, num_slices=None):
    """
    2.5. Đặc trưng biên dạng chiều rộng chai - Thickness Profile (TP)
    - Chia chiều cao Bounding Box Hb thành num_slices lát cắt ngang liên tiếp.
    - Tại mỗi lát cắt i, tính chiều rộng w(y) = xR(y) - xL(y) + 1 cho các hàng và lấy giá trị trung bình w_i.
    - Chuẩn hóa: t_i = w_i / Hb.
    - Mỗi giá trị biểu diễn độ rộng tương đối của một lát.
    
    Returns:
        Vector NumPy float32 kích thước (num_slices,)
    """
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    num_slices = load_config()['features']['tp']['slices'] if num_slices is None else num_slices
    if num_slices > hb:
        raise ValueError('Số lát TP lớn hơn chiều cao chai.')
    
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


def extract_lbp(gray_img, mask, bbox, lower_fraction=None):
    """
    2.6. Đặc trưng kết cấu cục bộ - Local Binary Pattern (LBP)
    - Áp dụng trên phần dưới chai được chỉ định bởi lower_fraction.
    - Bán kính R = 1, 8 điểm lân cận theo chiều kim đồng hồ bắt đầu từ p_{x-1, y-1}:
        (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)
    - So sánh với tâm: lân cận >= tâm -> 1, ngược lại -> 0.
    - Ghép 8 bit thành số 0..255.
    - Thống kê histogram 256 chiều trên các pixel hợp lệ trong vùng đã chọn.
    - Chuẩn hóa chia cho tổng số pixel hợp lệ.
    
    Returns:
        Vector NumPy float32 kích thước (256,) có tổng bằng 1.0
    """
    h, w = gray_img.shape
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    fraction = load_config()['features']['lbp']['lower_fraction'] if lower_fraction is None else lower_fraction
    numerator, denominator = fraction
    y_start = ymin + hb * (denominator - numerator) // denominator
    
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
    
    # 2. Giao với phần dưới chai đã cấu hình (y_start đến ymax).
    target_mask = np.zeros_like(eroded_mask)
    target_mask[y_start : ymax + 1, :] = eroded_mask[y_start : ymax + 1, :]
    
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


def extract_all_features(img_input, config=None):
    """
    Trích xuất toàn bộ 4 bộ đặc trưng của một ảnh chai rượu:
    Số chiều GCH/RCH/TP lấy từ cấu hình; LBP cơ bản luôn có 256 bin.
    
    Returns:
        dict gồm:
            'prep': dict tiền xử lý (mask, bbox, regions, image_bgr, hsv, gray)
            'gch', 'rch', 'tp': vector float32 theo cấu hình
            'lbp': vector float32 (256,)
            'bottle_pixels': int (số lượng pixel của chai rượu)
    """
    config = load_config() if config is None else config
    parameters = config['features']
    prep = preprocess_image(img_input, config)
    mask = prep['mask']
    bbox = prep['bbox']
    hsv_img = prep['image_hsv']
    gray_img = prep['image_gray']
    
    gch = extract_gch(hsv_img, mask, parameters['gch']['hsv_bins'])
    rch = extract_rch(hsv_img, mask, bbox, parameters['rch']['hsv_bins'], parameters['rch']['regions'])
    tp = extract_tp(mask, bbox, parameters['tp']['slices'])
    lbp = extract_lbp(gray_img, mask, bbox, parameters['lbp']['lower_fraction'])
    
    bottle_pixels = int(np.sum(mask > 0))
    
    return {
        'feature_signature': feature_signature(config),
        'prep': prep,
        'gch': gch,
        'rch': rch,
        'tp': tp,
        'lbp': lbp,
        'bottle_pixels': bottle_pixels
    }

