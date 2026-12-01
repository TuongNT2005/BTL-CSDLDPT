"""Đọc đúng 3 CSV đầu vào: cấu hình, danh sách query và điểm tham chiếu."""
from pathlib import Path
import csv
import hashlib
import math

import numpy as np

FEATURES = ("gch", "rch", "tp", "lbp")
CONFIG_COLUMNS = [
    "config_id", "gch_h", "gch_s", "gch_v", "rch_h", "rch_s", "rch_v",
    "rch_regions", "tp_slices", "lbp_fraction", "w_gch", "w_rch", "w_tp", "w_lbp", "note",
]


def read_csv(path, required_columns):
    """CSV dùng UTF-8 BOM để mở tiếng Việt trong Excel."""
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not set(required_columns).issubset(headers):
            raise ValueError(f"CSV {path.name} cần các cột: {', '.join(required_columns)}")
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"CSV rỗng hoặc có dòng thừa/thiếu trường: {path}")
    return rows


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_parameters(config):
    """Chuyển một dòng cấu hình thành tham số của bốn đặc trưng."""
    return {
        "gch": (config["gch_h"], config["gch_s"], config["gch_v"]),
        "rch": (config["rch_h"], config["rch_s"], config["rch_v"], config["rch_regions"]),
        "tp": (config["tp_slices"],),
        "lbp": tuple(int(number) for number in config["lbp_fraction"].split("/")),
    }


def load_configurations(path):
    configs = read_csv(path, CONFIG_COLUMNS)
    seen = set()
    for row in configs:
        config_id = row["config_id"].strip()
        if not config_id or config_id in seen:
            raise ValueError(f"Mã cấu hình trống hoặc bị lặp: {config_id}")
        seen.add(config_id)
        row["config_id"] = config_id
        for column in CONFIG_COLUMNS[1:9]:
            row[column] = int(row[column])
            if row[column] <= 0:
                raise ValueError(f"{config_id}: {column} phải là số nguyên dương.")
        for prefix in ("gch", "rch"):
            for channel, maximum in [("h", 180), ("s", 256), ("v", 256)]:
                if row[f"{prefix}_{channel}"] > maximum:
                    raise ValueError(f"{config_id}: số bin {prefix}_{channel} quá lớn.")
            size = math.prod(row[f"{prefix}_{channel}"] for channel in "hsv")
            if size > 65536:
                raise ValueError(f"{config_id}: histogram vượt 65.536 bin.")
        fraction = row["lbp_fraction"].split("/")
        if len(fraction) != 2 or not all(number.isdigit() for number in fraction):
            raise ValueError(f"{config_id}: lbp_fraction cần dạng 1/2 hoặc 2/3.")
        numerator, denominator = map(int, fraction)
        if not 0 < numerator <= denominator:
            raise ValueError(f"{config_id}: vùng LBP phải thuộc (0, 1].")
        weights = []
        for feature in FEATURES:
            weight = float(row[f"w_{feature}"])
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"{config_id}: trọng số phải hữu hạn và không âm.")
            row[f"w_{feature}"] = weight
            weights.append(weight)
        if not math.isclose(sum(weights), 1.0, abs_tol=1e-6):
            raise ValueError(f"{config_id}: tổng bốn trọng số phải bằng 1.")
    return configs


def load_gallery(directory):
    """Dùng tên tệp làm mã dễ đọc; bỏ các bản sao byte nếu có."""
    gallery, hashes, names = [], set(), set()
    paths = sorted(Path(directory).rglob("*"))
    for path in paths:
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        digest = sha256(path)
        if digest in hashes:
            continue
        if path.name in names:
            raise ValueError(f"Có hai ảnh khác nhau cùng tên: {path.name}")
        gallery.append({"filename": path.name, "path": path.resolve(), "sha256": digest})
        hashes.add(digest)
        names.add(path.name)
    if not gallery:
        raise ValueError(f"Kho ảnh rỗng: {directory}")
    # Hòa điểm được xử lý ổn định theo mã ảnh, không dựa vào loại rượu.
    return sorted(gallery, key=lambda item: item["sha256"])


def load_queries(path, gallery):
    queries = read_csv(path, ["query_id", "source_type", "image_path", "exclude_filename"])
    candidates = {item["filename"]: item for item in gallery}
    gallery_hashes = {item["sha256"] for item in gallery}
    seen = set()
    for row in queries:
        if not row["query_id"] or row["query_id"] in seen:
            raise ValueError(f"query_id trống hoặc bị lặp: {row['query_id']}")
        seen.add(row["query_id"])
        image_path = (Path(path).parent / row["image_path"]).resolve()
        if not image_path.is_file():
            raise ValueError(f"Thiếu ảnh truy vấn: {image_path}")
        row["path"] = image_path
        row["sha256"] = sha256(image_path)
        excluded = row["exclude_filename"]
        if row["source_type"] == "internal":
            if excluded not in candidates or candidates[excluded]["sha256"] != row["sha256"]:
                raise ValueError(f"{row['query_id']}: ảnh nguồn nội bộ không khớp exclude_filename.")
        elif row["source_type"] == "external":
            if excluded or row["sha256"] in gallery_hashes:
                raise ValueError(f"{row['query_id']}: ảnh ngoài bị trùng kho hoặc có exclude_filename.")
        else:
            raise ValueError("source_type phải là internal hoặc external.")
    return queries


def load_grades(path, queries, gallery):
    """Điểm -1 nghĩa là thiếu/tự khớp; tuyệt đối không tự thay điểm thiếu thành 0."""
    rows = read_csv(path, ["query_id", "candidate_filename", "grade", "assessor_type"])
    query_index = {query["query_id"]: i for i, query in enumerate(queries)}
    image_index = {image["filename"]: j for j, image in enumerate(gallery)}
    grades = np.full((len(queries), len(gallery)), -1, dtype=np.int8)
    eligible = np.array([[image["filename"] != query["exclude_filename"] for image in gallery]
                         for query in queries], dtype=bool)
    if not eligible.any(axis=1).all():
        raise ValueError("Mỗi query cần ít nhất một ảnh ứng viên hợp lệ.")
    seen = set()
    for row in rows:
        query_id, filename = row["query_id"], row["candidate_filename"]
        if query_id not in query_index or filename not in image_index:
            raise ValueError(f"Cặp điểm không có trong danh mục: {query_id}/{filename}")
        pair = query_id, filename
        if pair in seen:
            raise ValueError(f"Cặp điểm bị lặp: {query_id}/{filename}")
        seen.add(pair)
        i, j = query_index[query_id], image_index[filename]
        if not eligible[i, j]:
            raise ValueError(f"Không chấm ảnh tự khớp: {query_id}/{filename}")
        if not row["grade"].strip():
            continue
        value = float(row["grade"])
        if not math.isfinite(value) or value not in (0, 1, 2, 3):
            raise ValueError(f"Điểm phải thuộc 0–3: {query_id}/{filename}")
        grades[i, j] = int(value)
    missing = int(np.sum(eligible & (grades < 0)))
    if missing:
        raise ValueError(f"Thiếu {missing} điểm tham chiếu. Ô trống không được coi là điểm 0.")
    return grades, eligible
