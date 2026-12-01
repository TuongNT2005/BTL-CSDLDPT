"""Cấu hình C03451, dòng đầu trong bảng thực nghiệm của nhóm.

Đổi tham số đặc trưng ở đây thì cần chạy lại build_database.py.
Chỉ đổi trọng số thì không cần trích xuất lại vector.
"""
import json

CONFIG_ID = "C03451"
HSV_BINS = (8, 4, 4)
COLOR_BINS = HSV_BINS[0] * HSV_BINS[1] * HSV_BINS[2]
RCH_REGIONS = 4
TP_SLICES = 64
LBP_LOWER_FRACTION = (1, 2)
DEFAULT_WEIGHTS = {"gch": 0.0, "rch": 0.1, "tp": 0.7, "lbp": 0.2}
FEATURE_DIMS = {"gch": COLOR_BINS, "rch": COLOR_BINS * RCH_REGIONS,
                "tp": TP_SLICES, "lbp": 256}

# Lưu mô tả này trong CSDL để tránh nạp nhầm vector của một cấu hình cũ.
# Trọng số không nằm trong mô tả vì không ảnh hưởng quá trình trích xuất.
FEATURE_CONFIG = {
    "hsv_bins": list(HSV_BINS), "rch_regions": RCH_REGIONS, "tp_slices": TP_SLICES,
    "lbp_lower_fraction": list(LBP_LOWER_FRACTION), "lbp_neighbors": 8, "lbp_radius": 1,
    "white_threshold": 240, "close_kernel": 7,
}
FEATURE_SIGNATURE = json.dumps(FEATURE_CONFIG, sort_keys=True)
