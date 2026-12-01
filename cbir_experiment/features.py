"""Tiền xử lý, trích xuất và so khớp bốn đặc trưng GCH/RCH/TP/LBP."""
from pathlib import Path
import math

import cv2
import numpy as np


def preprocess_image(path):
    """Tách nền trắng, lấy thành phần lớn nhất và chuẩn bị các dữ liệu dùng chung."""
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (640, 480):
        raise ValueError(f"Ảnh cần đọc được và có kích thước 480×640: {path}")
    height, width = image.shape[:2]
    white = np.all(image >= 240, axis=2).astype(np.uint8) * 255
    flood = white.copy()
    flood_mask = np.zeros((height + 2, width + 2), np.uint8)
    seeds = [(0, 0), (width-1, 0), (0, height-1), (width-1, height-1),
             (width//2, 0), (width//2, height-1), (0, height//2), (width-1, height//2)]
    for x, y in seeds:
        if flood[y, x] == 255:
            cv2.floodFill(flood, flood_mask, (x, y), 128)
    mask = (flood != 128).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (components == largest).astype(np.uint8)
    rows, columns = np.where(mask > 0)
    if not len(rows) or mask.mean() > .95:
        raise ValueError(f"Không tách được chai khỏi nền: {path}")
    bbox = (int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max()))
    return {"mask": mask, "bbox": bbox, "hsv": cv2.cvtColor(image, cv2.COLOR_BGR2HSV),
            "gray": cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), "color_cache": {}, "lbp_cache": None}


def quantized_colors(prepared, bins):
    """Lượng tử HSV thành chỉ số bin, dùng lại khi GCH/RCH dùng cùng số bin."""
    bins = tuple(bins)
    if bins not in prepared["color_cache"]:
        h, s, v = [prepared["hsv"][:, :, axis].astype(np.int32) for axis in range(3)]
        hb, sb, vb = bins
        prepared["color_cache"][bins] = (h*hb//180)*(sb*vb) + (s*sb//256)*vb + v*vb//256
    return prepared["color_cache"][bins]


def normalized_histogram(values, size):
    if not len(values):
        raise ValueError("Vùng trích xuất không có pixel thuộc chai.")
    return np.bincount(values, minlength=size).astype(np.float32) / len(values)


def extract_gch(prepared, bins):
    colors = quantized_colors(prepared, bins)
    return normalized_histogram(colors[prepared["mask"] > 0], math.prod(bins))


def extract_rch(prepared, parameters):
    bins, region_count = parameters[:3], parameters[3]
    colors = quantized_colors(prepared, bins)
    _, ymin, _, ymax = prepared["bbox"]
    height = ymax - ymin + 1
    if region_count > height:
        raise ValueError("Số vùng RCH vượt chiều cao chai.")
    parts = []
    for region in range(region_count):
        start = ymin + region * height // region_count
        stop = ymin + (region + 1) * height // region_count
        pixels = colors[start:stop][prepared["mask"][start:stop] > 0]
        parts.append(normalized_histogram(pixels, math.prod(bins)))
    return np.concatenate(parts)


def extract_tp(prepared, slice_count):
    _, ymin, _, ymax = prepared["bbox"]
    height = ymax - ymin + 1
    if slice_count > height:
        raise ValueError("Số lát TP vượt chiều cao chai.")
    row_widths = []
    for row in prepared["mask"][ymin:ymax+1]:
        columns = np.where(row > 0)[0]
        row_widths.append(columns[-1] - columns[0] + 1 if len(columns) else 0)
    slices = np.array_split(row_widths, slice_count)
    return np.array([np.mean(part) / height for part in slices], dtype=np.float32)


def extract_lbp(prepared, fraction):
    """LBP 8 bit; chỉ nhận tâm có toàn bộ 8 láng giềng nằm trong chai."""
    if prepared["lbp_cache"] is None:
        gray = prepared["gray"].astype(np.int32)
        height, width = gray.shape
        center = gray[1:-1, 1:-1]
        codes = np.zeros_like(center)
        neighbors = [(-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1)]
        for bit, (dy, dx) in enumerate(neighbors):
            neighbor = gray[1+dy:height-1+dy, 1+dx:width-1+dx]
            codes |= (neighbor >= center).astype(np.int32) << (7-bit)
        lbp_map = np.zeros_like(gray)
        lbp_map[1:-1, 1:-1] = codes
        valid = cv2.erode(prepared["mask"], np.ones((3,3), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
        valid[[0,-1], :] = 0
        valid[:, [0,-1]] = 0
        prepared["lbp_cache"] = lbp_map, valid
    lbp_map, valid = prepared["lbp_cache"]
    _, ymin, _, ymax = prepared["bbox"]
    height = ymax - ymin + 1
    numerator, denominator = fraction
    start = ymin + height * (denominator - numerator) // denominator
    return normalized_histogram(lbp_map[start:ymax+1][valid[start:ymax+1] > 0], 256)


def extract_feature(prepared, name, parameters):
    """Một tên đặc trưng + một bộ tham số → một vector float32."""
    if name == "gch":
        vector = extract_gch(prepared, parameters)
    elif name == "rch":
        vector = extract_rch(prepared, parameters)
    elif name == "tp":
        vector = extract_tp(prepared, parameters[0])
    elif name == "lbp":
        vector = extract_lbp(prepared, parameters)
    else:
        raise ValueError(f"Đặc trưng chưa được hỗ trợ: {name}")
    if not np.isfinite(vector).all():
        raise ValueError(f"Vector {name} chứa giá trị không hợp lệ.")
    return vector.astype(np.float32)


def compute_similarities(name, parameters, query_vector, gallery_matrix):
    """Giữ công thức so khớp của demo; kết quả là một điểm cho mỗi ảnh kho."""
    minimum = np.minimum(gallery_matrix, query_vector)
    if name == "rch":
        regions = parameters[3]
        return minimum.reshape(len(gallery_matrix), regions, -1).sum(axis=2).mean(axis=1)
    if name == "tp":
        maximum = np.maximum(gallery_matrix, query_vector).sum(axis=1)
        return np.divide(minimum.sum(axis=1), maximum,
                         out=np.zeros(len(gallery_matrix), np.float32), where=maximum > 0)
    return minimum.sum(axis=1)
