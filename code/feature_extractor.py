import cv2
import numpy as np
from preprocessor import preprocess_image
from cbir_config import load_config
import math


def quantize_hsv(hsv_img, bins):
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
    bins = load_config()['features']['gch']['hsv_bins'] if bins is None else bins
    color_bins = quantize_hsv(hsv_img, bins)
    bottle_pixels = color_bins[mask > 0]

    hist = np.bincount(bottle_pixels, minlength=math.prod(bins)).astype(np.float32)
    total_pixels = len(bottle_pixels)
    if total_pixels > 0:
        hist /= total_pixels

    return hist


def extract_rch(hsv_img, mask, bbox, bins=None, region_count=None):
    if bins is None or region_count is None:
        parameters = load_config()['features']['rch']
        bins = parameters['hsv_bins'] if bins is None else bins
        region_count = parameters['regions'] if region_count is None else region_count
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1

    color_bins = quantize_hsv(hsv_img, bins)
    rch_parts = []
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
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    num_slices = load_config()['features']['tp']['slices'] if num_slices is None else num_slices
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
    h, w = gray_img.shape
    xmin, ymin, xmax, ymax = bbox
    hb = ymax - ymin + 1
    fraction = load_config()['features']['lbp']['lower_fraction'] if lower_fraction is None else lower_fraction
    numerator, denominator = fraction
    y_start = ymin + hb * (denominator - numerator) // denominator

    gray_int = gray_img.astype(np.int32)

    shifts = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1),
        (1, 1), (1, 0), (1, -1),
        (0, -1)
    ]

    lbp_map = np.zeros((h, w), dtype=np.int32)
    center = gray_int[1:h-1, 1:w-1]

    code = np.zeros(center.shape, dtype=np.int32)
    for bit_idx, (dy, dx) in enumerate(shifts):
        neighbor = gray_int[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        code |= ((neighbor >= center).astype(np.int32) << (7 - bit_idx))

    lbp_map[1:h-1, 1:w-1] = code

    kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
    eroded_mask = cv2.erode((mask > 0).astype(np.uint8), kernel_3x3, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    target_mask = np.zeros_like(eroded_mask)
    target_mask[y_start : ymax + 1, :] = eroded_mask[y_start : ymax + 1, :]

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
        hist = np.zeros(256, dtype=np.float32)

    return hist


def extract_all_features(img_input, config=None):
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
        'prep': prep,
        'gch': gch,
        'rch': rch,
        'tp': tp,
        'lbp': lbp,
        'bottle_pixels': bottle_pixels
    }

