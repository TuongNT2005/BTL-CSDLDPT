"""Trích xuất lại toàn kho bằng cấu hình hiện tại rồi thay CSDL sau khi kiểm tra.

Chạy: python build_database.py
CSDL đang dùng được giữ nguyên nếu quá trình trích xuất thất bại.
"""
from pathlib import Path
import os
import sys
import tempfile
import time

import cv2
import numpy as np

from cbir_config import CONFIG_ID, FEATURE_DIMS
from database import WineDatabase
from feature_extractor import extract_all_features

CATEGORIES = ['Champagne', 'Port', 'Sherry', 'Spark', 'White wine']


def build_database(images_root_dir=None, db_path=None):
    code_dir = Path(__file__).resolve().parent
    project_root = code_dir.parent
    images_root = Path(images_root_dir or project_root / 'wine_images').resolve()
    destination = Path(db_path or code_dir / 'wine_database.db').resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    images = []
    for category in CATEGORIES:
        directory = images_root / category
        if not directory.is_dir():
            raise FileNotFoundError(f'Thiếu thư mục danh mục: {directory}')
        images.extend((category, path) for path in sorted(directory.iterdir())
                      if path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not images:
        raise ValueError('Kho ảnh rỗng; không thay thế CSDL đang dùng.')

    print(f'Cấu hình {CONFIG_ID}: {FEATURE_DIMS}', flush=True)
    print(f'Trích xuất {len(images)} ảnh từ {images_root}', flush=True)
    started = time.perf_counter()
    # Dựng trong thư mục tạm cùng ổ đĩa để chỉ thay DB khi toàn bộ vector hợp lệ.
    with tempfile.TemporaryDirectory(prefix='.build_cbir_', dir=destination.parent) as temporary:
        staged_path = Path(temporary) / 'wine_database.db'
        db = WineDatabase(str(staged_path))
        for number, (category, path) in enumerate(images, 1):
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Không đọc được ảnh: {path}')
            features = extract_all_features(image)
            height, width = image.shape[:2]
            db.insert_image_record(
                category_name=category, filename=path.name,
                filepath=os.path.relpath(path, project_root), width=width, height=height,
                bbox=features['prep']['bbox'], bottle_pixels=features['bottle_pixels'],
                gch=features['gch'], rch=features['rch'], tp=features['tp'], lbp=features['lbp'])
            if number % 100 == 0 or number == len(images):
                print(f'  Đã xử lý {number}/{len(images)} ảnh.', flush=True)

        db.save_feature_config()
        metadata, matrices = db.load_all_features_matrix()
        if len(metadata) != len(images) or any(matrix.shape != (len(images), FEATURE_DIMS[name])
                                               for name, matrix in matrices.items()):
            raise ValueError('Số ảnh/vector không đúng; giữ nguyên CSDL cũ.')
        with db.get_connection() as connection:
            if connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('CSDL tạm không vượt kiểm tra tính toàn vẹn.')
        os.replace(staged_path, destination)

    print(f'Đã cập nhật {len(images)} ảnh vào {destination} ({time.perf_counter()-started:.1f}s).', flush=True)
    return len(images)


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    build_database()
