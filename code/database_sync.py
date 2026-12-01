"""Tự đồng bộ CSDL lúc khởi động: kiểm tra → dựng lại nếu cần → dùng vector."""
from contextlib import closing
from pathlib import Path
import sqlite3
import threading

import numpy as np

from cbir_config import (validate_config, feature_dimensions, feature_signature,
                         DATABASE_PATH, IMAGES_DIR)
from build_database import scan_images, build_database

# Tránh hai phiên giao diện trong cùng tiến trình cùng dựng CSDL.
SYNC_LOCK = threading.Lock()


def get_update_reason(db_path, config, source_signature, image_count):
    """Chỉ đọc DB để kiểm tra, trả None nếu dùng lại được các vector hiện tại."""
    path = Path(db_path).resolve()
    if not path.is_file():
        return 'Chưa có CSDL.'
    try:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as connection:
            settings = dict(connection.execute('SELECT name, value FROM feature_settings'))
            if settings.get('feature_config') != feature_signature(config):
                return 'Tham số trích xuất đặc trưng đã thay đổi.'
            if settings.get('source_signature') != source_signature:
                return 'Nội dung hoặc danh sách ảnh trong kho đã thay đổi.'
            stored_count = connection.execute('SELECT COUNT(*) FROM images JOIN features ON images.id=features.image_id').fetchone()[0]
            if stored_count != image_count:
                return 'Số bản ghi ảnh/vector chưa đầy đủ.'
            dimensions = feature_dimensions(config)
            rows = connection.execute('SELECT gch_blob, rch_blob, tp_blob, lbp_blob FROM features').fetchall()
            if len(rows) != image_count:
                return 'Số bản ghi đặc trưng không khớp kho ảnh.'
            for row in rows:
                for blob, size in zip(row, dimensions.values()):
                    vector = np.frombuffer(blob, dtype=np.float32)
                    if vector.shape != (size,) or not np.isfinite(vector).all():
                        return 'Vector trong CSDL không hợp lệ.'
    except (sqlite3.DatabaseError, ValueError, TypeError):
        return 'CSDL chưa có thông tin cấu hình hoặc chưa đúng định dạng.'
    return None


def ensure_database(config, db_path=DATABASE_PATH, images_root_dir=IMAGES_DIR, progress=print):
    """Đổi trọng số/tên/top-k không dựng lại; đổi đặc trưng hoặc ảnh thì dựng lại."""
    config = validate_config(config)
    with SYNC_LOCK:
        images, source_signature = scan_images(images_root_dir)
        reason = get_update_reason(db_path, config, source_signature, len(images))
        if reason:
            progress(f'{reason} Tự động cập nhật đặc trưng...')
            build_database(images_root_dir, db_path, config, progress)
        else:
            progress('CSDL đã khớp cấu hình và kho ảnh; dùng lại vector hiện có.')
    return {'rebuilt': reason is not None, 'reason': reason, 'image_count': len(images)}
