import cv2
import numpy as np
from pathlib import Path
from cbir_config import load_config


def segment_bottle(img_bgr, white_threshold=240, close_kernel=7):
    h, w = img_bgr.shape[:2]

    is_white = np.all(img_bgr >= white_threshold, axis=2).astype(np.uint8) * 255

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

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_kernel, close_kernel))
    bottle_mask = cv2.morphologyEx(bottle_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bottle_mask)
    if num_labels > 1:
        max_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        bottle_mask = (labels == max_label).astype(np.uint8)

    ys, xs = np.where(bottle_mask > 0)
    ymin, ymax = int(np.min(ys)), int(np.max(ys))
    xmin, xmax = int(np.min(xs)), int(np.max(xs))

    return bottle_mask, (xmin, ymin, xmax, ymax)


def get_bottle_regions(bbox, region_count=None):
    if region_count is None:
        region_count = load_config()['features']['rch']['regions']
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    wb = xmax - xmin + 1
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
    if isinstance(img_input, (str, Path)):
        img_bgr = cv2.imdecode(np.frombuffer(Path(img_input).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Không thể đọc ảnh từ đường dẫn: {img_input}")
    else:
        img_bgr = img_input.copy()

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

