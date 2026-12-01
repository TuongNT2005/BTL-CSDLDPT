"""Dựng CSDL bằng cấu hình được truyền vào; chỉ thay DB sau khi toàn bộ ảnh hợp lệ."""
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np

from cbir_config import (load_config, validate_config, feature_dimensions,
                         DATABASE_PATH, IMAGES_DIR, PROJECT_DIR)
from database import WineDatabase
from feature_extractor import extract_all_features


def scan_images(images_root_dir):
    """Lấy danh sách ảnh và mã nhận diện nội dung của toàn bộ kho."""
    root = Path(images_root_dir).resolve()
    images, names = [], {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        filename = path.name.casefold()
        if filename in names:
            if names[filename] == digest:
                continue  # Bỏ bản sao cùng tên, cùng byte.
            raise ValueError(f'Hai ảnh khác nhau cùng tên: {path.name}')
        names[filename] = digest
        relative = path.relative_to(root)
        images.append({'path': path, 'relative_path': relative.as_posix(),
                       'category': relative.parts[0] if len(relative.parts) > 1 else 'Khác',
                       'sha256': digest})
    if not images:
        raise ValueError(f'Không có ảnh trong kho: {root}')
    description = {'root': str(root), 'images': [(r['relative_path'], r['sha256']) for r in images]}
    signature = hashlib.sha256(json.dumps(description, sort_keys=True).encode('utf-8')).hexdigest()
    return images, signature


def build_database(images_root_dir=None, db_path=None, config=None, progress=print):
    config = load_config() if config is None else validate_config(config)
    dimensions = feature_dimensions(config)
    images_root = Path(images_root_dir or IMAGES_DIR).resolve()
    destination = Path(db_path or DATABASE_PATH).resolve()
    images, source_signature = scan_images(images_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    progress(f"Trích xuất {len(images)} ảnh theo {config['name']}: {dimensions}")
    started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix='.build_cbir_', dir=destination.parent) as temporary:
        staged_path = Path(temporary) / 'wine_database.db'
        db = WineDatabase(staged_path, config)
        for number, item in enumerate(images, 1):
            path = item['path']
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError(f'Ảnh bị sửa trong lúc trích xuất: {path}')
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Không đọc được ảnh: {path}')
            features = extract_all_features(image, config)
            height, width = image.shape[:2]
            stored_path = path.relative_to(PROJECT_DIR) if path.is_relative_to(PROJECT_DIR) else path
            db.insert_image_record(
                category_name=item['category'], filename=path.name, filepath=stored_path.as_posix(),
                width=width, height=height, bbox=features['prep']['bbox'],
                bottle_pixels=features['bottle_pixels'], gch=features['gch'], rch=features['rch'],
                tp=features['tp'], lbp=features['lbp'])
            if number % 100 == 0 or number == len(images):
                progress(f'  Đã trích xuất {number}/{len(images)} ảnh.')

        if scan_images(images_root)[1] != source_signature:
            raise ValueError('Kho ảnh đã thay đổi trong lúc trích xuất; giữ nguyên CSDL cũ.')
        db.save_feature_config(source_signature)
        metadata, matrices = db.load_all_features_matrix()
        if len(metadata) != len(images) or any(matrix.shape != (len(images), dimensions[name])
                                               for name, matrix in matrices.items()):
            raise ValueError('Số ảnh/vector không đúng; giữ nguyên CSDL cũ.')
        with db.get_connection() as connection:
            if connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('CSDL tạm không vượt kiểm tra tính toàn vẹn.')
        os.replace(staged_path, destination)

    progress(f'Đã cập nhật CSDL ({time.perf_counter()-started:.1f} giây).')
    return len(images)


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    build_database()
