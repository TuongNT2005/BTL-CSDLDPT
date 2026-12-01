"""
Module Cơ sở dữ liệu (Database Management)
Quản trị dữ liệu hình ảnh và các bộ đặc trưng trích xuất bằng SQLite 3:
- Bảng categories: Lưu thông tin các dòng rượu (Champagne, Port, Sherry, Spark, White wine).
- Bảng images: Lưu metadata hình ảnh (tên file, đường dẫn, kích thước, bounding box, số lượng pixel chai).
- Bảng features: Lưu trữ các vector đặc trưng (GCH, RCH, TP, LBP) dưới dạng BLOB nhị phân float32.
- Hỗ trợ đánh chỉ mục (Index) trên category_id và filename để tối ưu tốc độ tra cứu.
"""

import os
import sqlite3
import numpy as np
from contextlib import contextmanager
from cbir_config import load_config, feature_dimensions, feature_signature


DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine_database.db")


class WineDatabase:
    def __init__(self, db_path=None, config=None):
        self.config = load_config() if config is None else config
        self.dimensions = feature_dimensions(self.config)
        self.signature = feature_signature(self.config)
        self.db_path = str(db_path or DEFAULT_DB_PATH)
        self.init_database()

    @contextmanager
    def get_connection(self):
        """Commit/rollback rồi luôn đóng kết nối, tránh giữ khóa tệp SQLite."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_database(self):
        """Khởi tạo cấu trúc bảng và các chỉ mục trong CSDL."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 1. Bảng danh mục rượu (Categories)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                description TEXT
            );
            """)
            
            # 2. Bảng hình ảnh (Images)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category_id INTEGER NOT NULL,
                filename TEXT UNIQUE NOT NULL,
                filepath TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                bbox_xmin INTEGER NOT NULL,
                bbox_ymin INTEGER NOT NULL,
                bbox_xmax INTEGER NOT NULL,
                bbox_ymax INTEGER NOT NULL,
                bottle_pixels INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (category_id) REFERENCES categories (id) ON DELETE CASCADE
            );
            """)
            
            # 3. Bảng đặc trưng (Features)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS features (
                image_id INTEGER PRIMARY KEY,
                gch_blob BLOB NOT NULL,
                rch_blob BLOB NOT NULL,
                tp_blob BLOB NOT NULL,
                lbp_blob BLOB NOT NULL,
                FOREIGN KEY (image_id) REFERENCES images (id) ON DELETE CASCADE
            );
            """)
            
            # 4. Tạo chỉ mục (Index)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_category ON images (category_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_filename ON images (filename);")
            cursor.execute("CREATE TABLE IF NOT EXISTS feature_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);")
            
            conn.commit()

    def save_feature_config(self, source_signature):
        """Chỉ gọi sau khi đã trích xuất xong toàn bộ ảnh bằng cùng cấu hình."""
        with self.get_connection() as conn:
            conn.execute("INSERT OR REPLACE INTO feature_settings VALUES (?, ?)",
                         ("feature_config", self.signature))
            conn.execute("INSERT OR REPLACE INTO feature_settings VALUES (?, ?)",
                         ("source_signature", source_signature))

    def get_or_create_category(self, category_name, description=""):
        """Lấy id danh mục hoặc tạo mới nếu chưa tồn tại."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM categories WHERE name = ?", (category_name,))
            row = cursor.fetchone()
            if row:
                return row['id']
            cursor.execute("INSERT INTO categories (name, description) VALUES (?, ?)", (category_name, description))
            conn.commit()
            return cursor.lastrowid

    def insert_image_record(self, category_name, filename, filepath, width, height, bbox, bottle_pixels, gch, rch, tp, lbp):
        """
        Thêm một bản ghi ảnh và các vector đặc trưng tương ứng vào CSDL.
        """
        category_id = self.get_or_create_category(category_name)
        xmin, ymin, xmax, ymax = bbox

        for name, vector in {"gch": gch, "rch": rch, "tp": tp, "lbp": lbp}.items():
            if np.shape(vector) != (self.dimensions[name],) or not np.isfinite(vector).all():
                raise ValueError(f"Vector {name} phải có {self.dimensions[name]} chiều và hữu hạn.")
        
        gch_blob = np.ascontiguousarray(gch, dtype=np.float32).tobytes()
        rch_blob = np.ascontiguousarray(rch, dtype=np.float32).tobytes()
        tp_blob = np.ascontiguousarray(tp, dtype=np.float32).tobytes()
        lbp_blob = np.ascontiguousarray(lbp, dtype=np.float32).tobytes()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO images (
                category_id, filename, filepath, width, height,
                bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax, bottle_pixels
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (category_id, filename, filepath, width, height, xmin, ymin, xmax, ymax, bottle_pixels))
            
            image_id = cursor.lastrowid
            
            cursor.execute("""
            INSERT OR REPLACE INTO features (
                image_id, gch_blob, rch_blob, tp_blob, lbp_blob
            ) VALUES (?, ?, ?, ?, ?);
            """, (image_id, gch_blob, rch_blob, tp_blob, lbp_blob))
            
            conn.commit()
            return image_id

    def load_all_features_matrix(self):
        """
        Nạp toàn bộ ma trận đặc trưng từ CSDL lên RAM để phục vụ tìm kiếm tức thời:
        Returns:
            metadata: Danh sách dict thông tin metadata của tất cả các ảnh.
            feature_matrices: Dict gồm 4 ma trận NumPy float32 (gch, rch, tp, lbp).
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = """
            SELECT 
                img.id, img.filename, img.filepath, cat.name AS category,
                img.width, img.height, img.bbox_xmin, img.bbox_ymin, img.bbox_xmax, img.bbox_ymax,
                img.bottle_pixels,
                feat.gch_blob, feat.rch_blob, feat.tp_blob, feat.lbp_blob
            FROM images img
            JOIN categories cat ON img.category_id = cat.id
            JOIN features feat ON img.id = feat.image_id
            ORDER BY img.id ASC;
            """
            cursor.execute(query)
            rows = cursor.fetchall()
            config = conn.execute("SELECT value FROM feature_settings WHERE name = 'feature_config'").fetchone()
            if rows and (config is None or config['value'] != self.signature):
                raise ValueError("CSDL chưa khớp cấu hình đặc trưng hiện tại.")

        if not rows:
            return [], {name: np.empty((0, size), dtype=np.float32) for name, size in self.dimensions.items()}

        metadata = []
        gch_list, rch_list, tp_list, lbp_list = [], [], [], []

        for row in rows:
            for name, size in self.dimensions.items():
                vector = np.frombuffer(row[f'{name}_blob'], dtype=np.float32)
                if vector.shape != (size,) or not np.isfinite(vector).all():
                    raise ValueError(f"Vector {name} của {row['filename']} không đúng cấu hình; cần dựng lại CSDL.")
            metadata.append({
                'id': row['id'],
                'filename': row['filename'],
                'filepath': row['filepath'],
                'category': row['category'],
                'width': row['width'],
                'height': row['height'],
                'bbox': (row['bbox_xmin'], row['bbox_ymin'], row['bbox_xmax'], row['bbox_ymax']),
                'bottle_pixels': row['bottle_pixels']
            })
            gch_list.append(np.frombuffer(row['gch_blob'], dtype=np.float32))
            rch_list.append(np.frombuffer(row['rch_blob'], dtype=np.float32))
            tp_list.append(np.frombuffer(row['tp_blob'], dtype=np.float32))
            lbp_list.append(np.frombuffer(row['lbp_blob'], dtype=np.float32))

        feature_matrices = {
            'gch': np.vstack(gch_list),
            'rch': np.vstack(rch_list),
            'tp': np.vstack(tp_list),
            'lbp': np.vstack(lbp_list)
        }

        return metadata, feature_matrices

    def get_statistics(self):
        """Thống kê số lượng ảnh theo từng danh mục trong CSDL."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT cat.name AS category, COUNT(img.id) AS count
            FROM categories cat
            LEFT JOIN images img ON cat.id = img.category_id
            GROUP BY cat.id, cat.name
            ORDER BY count DESC;
            """)
            category_counts = [dict(row) for row in cursor.fetchall()]
            
            cursor.execute("SELECT COUNT(*) AS total_images FROM images;")
            total_images = cursor.fetchone()['total_images']
            
            cursor.execute("SELECT COUNT(*) AS total_features FROM features;")
            total_features = cursor.fetchone()['total_features']
            
        return {
            'total_images': total_images,
            'total_features': total_features,
            'category_counts': category_counts
        }

