from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import os
import tempfile

import cv2
import numpy as np

from .common import StudyError, canonical, file_sha, fingerprint
from .config import dimension, validate_feature


def implementation_key():
    return fingerprint({"features_code": file_sha(Path(__file__)),
                        "config_code": file_sha(Path(__file__).with_name("config.py")),
                        "opencv": cv2.__version__, "numpy": np.__version__})


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".cache-", suffix=".npz")
    os.close(fd)
    try:
        # Only numeric/string arrays are written. Never load object arrays/pickles.
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def segment(image, config):
    h, w = image.shape[:2]
    white = np.all(image >= config["white_threshold"], axis=2).astype(np.uint8) * 255
    flood = white.copy()
    work_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x, y in [(0,0),(w-1,0),(0,h-1),(w-1,h-1),(w//2,0),(w//2,h-1),(0,h//2),(w-1,h//2)]:
        if flood[y, x] == 255:
            cv2.floodFill(flood, work_mask, (x, y), 128)
    mask = (flood != 128).astype(np.uint8)
    n = config["close_kernel"]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (n, n)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == selected).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if not len(ys) or mask.mean() > .95:
        raise StudyError("Không tạo được mặt nạ chai hợp lệ; cần kiểm tra ảnh hoặc tiền xử lý.")
    return mask, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


@dataclass
class Prepared:
    image: np.ndarray
    mask: np.ndarray
    bbox: tuple
    hsv: np.ndarray
    gray: np.ndarray
    quantized: dict = field(default_factory=dict)
    lbp_map: np.ndarray | None = None
    eroded: np.ndarray | None = None
    widths: np.ndarray | None = None


def prepare_image(path, config, cache_dir=None, expected_sha=None):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha and digest != expected_sha:
        raise StudyError(f"Ảnh thay đổi trong khi chạy: {path}")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise StudyError(f"OpenCV không đọc được ảnh: {path}")
    key = fingerprint({"image": digest, "preprocessing": config, "implementation": implementation_key()})
    file = Path(cache_dir) / "preprocessing" / f"{key}.npz" if cache_dir else None
    if file and file.exists():
        try:
            with np.load(file, allow_pickle=False) as stored:
                if str(stored["key"].item()) != key:
                    raise StudyError(f"Sai khóa bộ nhớ đệm: {file}")
                mask = stored["mask"]
                bbox = tuple(int(v) for v in stored["bbox"])
            if mask.shape != image.shape[:2] or mask.dtype != np.uint8 or len(bbox) != 4 or not mask.any():
                raise StudyError(f"Bộ nhớ đệm tiền xử lý không hợp lệ: {file}")
        except (OSError, ValueError, KeyError) as exc:
            raise StudyError(f"Bộ nhớ đệm hỏng: {file}. Xóa tệp này rồi chạy lại.") from exc
    else:
        mask, bbox = segment(image, config)
        if file:
            atomic_npz(file, key=np.array(key), mask=mask, bbox=np.array(bbox, dtype=np.int32))
    return Prepared(image, mask, bbox, cv2.cvtColor(image, cv2.COLOR_BGR2HSV), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))


def quantize(prepared, bins):
    key = tuple(bins)
    if key not in prepared.quantized:
        h, s, v = (prepared.hsv[:, :, channel].astype(np.int32) for channel in range(3))
        hb, sb, vb = bins
        prepared.quantized[key] = (h * hb // 180) * (sb * vb) + (s * sb // 256) * vb + v * vb // 256
    return prepared.quantized[key]


def histogram(values, size):
    if not len(values):
        raise StudyError("Vùng trích xuất không có pixel hợp lệ; không tạo vector toàn 0.")
    counts = np.bincount(values, minlength=size).astype(np.float32)
    return counts / len(values)


def extract(kind, parameters, prepared):
    validate_feature(kind, parameters)
    xmin, ymin, xmax, ymax = prepared.bbox
    height = ymax - ymin + 1
    if kind in ("gch", "rch"):
        quantized = quantize(prepared, parameters["hsv_bins"])
        size = int(np.prod(parameters["hsv_bins"]))
        if kind == "gch":
            result = histogram(quantized[prepared.mask > 0], size)
        else:
            regions = parameters["regions"]
            if regions > height:
                raise StudyError("Số vùng RCH lớn hơn chiều cao chai.")
            boundaries = [ymin + i * height // regions for i in range(regions + 1)]
            result = np.concatenate([histogram(quantized[a:b][prepared.mask[a:b] > 0], size)
                                     for a, b in zip(boundaries[:-1], boundaries[1:])])
    elif kind == "tp":
        slices = parameters["slices"]
        if slices > height:
            raise StudyError("Số lát TP lớn hơn chiều cao chai; không tạo lát rỗng.")
        if prepared.widths is None:
            rows = prepared.mask[ymin:ymax+1] > 0
            left = rows.argmax(axis=1)
            right = rows.shape[1] - 1 - rows[:, ::-1].argmax(axis=1)
            prepared.widths = np.where(rows.any(axis=1), right - left + 1, 0)
        result = np.array([float(np.mean(chunk)) / height for chunk in np.array_split(prepared.widths, slices)], dtype=np.float32)
    else:
        if prepared.lbp_map is None:
            gray = prepared.gray.astype(np.int32)
            h, w = gray.shape
            center = gray[1:h-1, 1:w-1]
            code = np.zeros_like(center, dtype=np.int32)
            shifts = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
            for index, (dy, dx) in enumerate(shifts):
                neighbor = gray[1+dy:h-1+dy, 1+dx:w-1+dx]
                code |= (neighbor >= center).astype(np.int32) << (7-index)
            prepared.lbp_map = np.zeros_like(gray)
            prepared.lbp_map[1:h-1, 1:w-1] = code
            prepared.eroded = cv2.erode(prepared.mask, np.ones((3,3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            prepared.eroded[[0,-1], :] = 0
            prepared.eroded[:, [0,-1]] = 0
        numerator, denominator = parameters["lower_fraction"]
        start = ymin + height * (denominator-numerator) // denominator
        result = histogram(prepared.lbp_map[start:ymax+1][prepared.eroded[start:ymax+1] > 0], 256)
    result = np.asarray(result, dtype=np.float32)
    validate_vectors(kind, parameters, result[None, :])
    return result


def validate_vectors(kind, parameters, matrix):
    if matrix.ndim != 2 or matrix.shape[1] != dimension(kind, parameters):
        raise StudyError(f"Sai số chiều vector {kind}.")
    if matrix.dtype != np.float32 or not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise StudyError(f"Vector {kind} có dữ liệu không hợp lệ.")
    if kind in ("gch", "lbp") and not np.allclose(matrix.sum(axis=1), 1, atol=1e-5):
        raise StudyError(f"Histogram {kind} chưa chuẩn hóa.")
    if kind == "rch":
        blocks = matrix.reshape(len(matrix), parameters["regions"], -1)
        if not np.allclose(blocks.sum(axis=2), 1, atol=1e-5):
            raise StudyError("Histogram RCH từng vùng chưa chuẩn hóa.")


def similarities(kind, parameters, query, gallery):
    validate_vectors(kind, parameters, gallery)
    validate_vectors(kind, parameters, query[None, :])
    minimum = np.minimum(gallery, query)
    if kind == "tp":
        denominator = np.maximum(gallery, query).sum(axis=1)
        result = np.divide(minimum.sum(axis=1), denominator, out=np.zeros(len(gallery), dtype=np.float32), where=denominator > 0)
    elif kind == "rch":
        result = minimum.reshape(len(gallery), parameters["regions"], -1).sum(axis=2).mean(axis=1)
    else:
        result = minimum.sum(axis=1)
    return result.astype(np.float32)
