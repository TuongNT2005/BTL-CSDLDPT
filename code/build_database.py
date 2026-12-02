"""Nạp cấu hình, trích đặc trưng, phân cụm TP rồi lưu vào SQLite.

Chạy từ thư mục gốc dự án: python code/build_database.py
"""
from pathlib import Path
import sys

import numpy as np

from cbir_config import load_config, DATABASE_PATH, IMAGES_DIR, PROJECT_DIR
from database import WineDatabase
from feature_extractor import extract_all_features
from tp_clustering import cluster_tp


def build_database(images_root_dir=None, db_path=None, config=None, progress=print):
    # 1. Nạp cấu hình và liệt kê ảnh theo thứ tự cố định.
    config = load_config() if config is None else config
    images_root = Path(images_root_dir or IMAGES_DIR).resolve()
    destination = Path(db_path or DATABASE_PATH).resolve()
    images = sorted(path for path in images_root.rglob('*')
                    if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})

    # 2. Trích đặc trưng. Chỉ giữ thông tin ảnh và bốn vector trong RAM.
    records = []
    progress(f'Trích xuất đặc trưng của {len(images)} ảnh...')
    for number, path in enumerate(images, 1):
        features = extract_all_features(path, config)
        height, width = features['prep']['image_bgr'].shape[:2]
        stored_path = path.relative_to(PROJECT_DIR) if path.is_relative_to(PROJECT_DIR) else path
        records.append(dict(
            filename=path.name, filepath=stored_path.as_posix(), width=width, height=height,
            bbox=features['prep']['bbox'], bottle_pixels=features['bottle_pixels'],
            gch=features['gch'], rch=features['rch'], tp=features['tp'], lbp=features['lbp']))
        if number % 100 == 0 or number == len(images):
            progress(f'  Đã trích xuất {number}/{len(images)} ảnh.')

    # 3. Phân cụm các vector TP vừa trích xuất.
    model = None
    if config['clustering']['enabled']:
        vectors = np.stack([record['tp'] for record in records])
        model = cluster_tp(vectors, config['clustering'], progress)

    # 4. Ghi lại toàn bộ dữ liệu ảnh, vector và kết quả phân cụm.
    destination.parent.mkdir(parents=True, exist_ok=True)
    db = WineDatabase(destination, config)
    with db.get_connection() as connection:
        connection.execute('DELETE FROM images')
    image_ids = np.array([db.insert_image_record(**record) for record in records], dtype=np.int64)
    if model is not None:
        db.save_clusters(image_ids, model.labels, image_ids[model.medoid_rows])

    progress(f'Đã lưu {len(records)} ảnh vào CSDL.')
    return len(records)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    build_database()
