from contextlib import contextmanager
from pathlib import Path
import sqlite3

import numpy as np

from cbir_config import load_config, feature_dimensions


DEFAULT_DB_PATH = Path(__file__).with_name('wine_database.db')
IMAGE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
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
    gch_blob BLOB NOT NULL,
    rch_blob BLOB NOT NULL,
    tp_blob BLOB NOT NULL,
    lbp_blob BLOB NOT NULL,
    cluster_id INTEGER CHECK (cluster_id >= 0),
    is_medoid INTEGER NOT NULL DEFAULT 0 CHECK (is_medoid IN (0, 1))
)
"""
METADATA_COLUMNS = ('id, filename, filepath, width, height, bbox_xmin, bbox_ymin, '
                    'bbox_xmax, bbox_ymax, bottle_pixels, cluster_id')


class WineDatabase:
    def __init__(self, db_path=None, config=None, read_only=False):
        self.config = load_config() if config is None else config
        self.dimensions = feature_dimensions(self.config)
        self.db_path = str(db_path or DEFAULT_DB_PATH)
        self.read_only = read_only
        if read_only:
            if not Path(self.db_path).is_file():
                raise ValueError('Chưa có CSDL. Hãy chạy cap_nhat_du_lieu.bat trước.')
        else:
            self.init_database()

    @contextmanager
    def get_connection(self):
        if self.read_only:
            connection = sqlite3.connect(Path(self.db_path).resolve().as_uri() + '?mode=ro', uri=True)
        else:
            connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def init_database(self):
        with self.get_connection() as connection:
            connection.execute(IMAGE_TABLE_SQL)
            connection.execute('CREATE INDEX IF NOT EXISTS idx_images_cluster ON images(cluster_id)')
            connection.execute('''CREATE UNIQUE INDEX IF NOT EXISTS idx_images_medoid
                                  ON images(cluster_id) WHERE is_medoid=1''')

    def insert_image_record(self, filename, filepath, width, height, bbox,
                            bottle_pixels, gch, rch, tp, lbp):
        blobs = [np.ascontiguousarray(vector, dtype=np.float32).tobytes()
                 for vector in (gch, rch, tp, lbp)]
        with self.get_connection() as connection:
            cursor = connection.execute('''
                INSERT OR REPLACE INTO images (
                    filename, filepath, width, height, bbox_xmin, bbox_ymin,
                    bbox_xmax, bbox_ymax, bottle_pixels,
                    gch_blob, rch_blob, tp_blob, lbp_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (filename, filepath, width, height, *bbox, bottle_pixels, *blobs))
            return cursor.lastrowid

    @staticmethod
    def _metadata(row):
        return dict(id=row['id'], filename=row['filename'], filepath=row['filepath'],
                    width=row['width'], height=row['height'],
                    bbox=(row['bbox_xmin'], row['bbox_ymin'], row['bbox_xmax'], row['bbox_ymax']),
                    bottle_pixels=row['bottle_pixels'], cluster_id=row['cluster_id'])

    def _empty_features(self):
        return [], {name: np.empty((0, size), dtype=np.float32)
                    for name, size in self.dimensions.items()}

    def load_all_features_matrix(self, image_ids=None, cluster_ids=None, excluded_ids=()):
        conditions, parameters = [], []
        for column, values in [('cluster_id', cluster_ids), ('id', image_ids)]:
            if values is not None:
                values = list(values)
                if not values:
                    return self._empty_features()
                conditions.append(column + ' IN (' + ','.join('?' for _ in values) + ')')
                parameters.extend(map(int, values))
        if excluded_ids:
            conditions.append('id NOT IN (' + ','.join('?' for _ in excluded_ids) + ')')
            parameters.extend(map(int, excluded_ids))
        query = f'SELECT {METADATA_COLUMNS}, gch_blob, rch_blob, tp_blob, lbp_blob FROM images'
        if conditions:
            query += ' WHERE ' + ' AND '.join(conditions)
        query += ' ORDER BY id'
        with self.get_connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        if not rows:
            return self._empty_features()
        vectors = {
            name: np.vstack([np.frombuffer(row[f'{name}_blob'], dtype=np.float32) for row in rows])
            for name in self.dimensions
        }
        return [self._metadata(row) for row in rows], vectors

    def load_features_by_clusters(self, cluster_ids, excluded_ids=()):
        return self.load_all_features_matrix(cluster_ids=cluster_ids, excluded_ids=excluded_ids)

    def load_features_by_ids(self, image_ids):
        return self.load_all_features_matrix(image_ids=list(image_ids))

    def load_metadata(self):
        with self.get_connection() as connection:
            rows = connection.execute(f'SELECT {METADATA_COLUMNS} FROM images ORDER BY id').fetchall()
        return [self._metadata(row) for row in rows]

    def load_tp_bank(self):
        with self.get_connection() as connection:
            rows = connection.execute('SELECT id, tp_blob FROM images ORDER BY id').fetchall()
        vectors = [np.frombuffer(row['tp_blob'], dtype=np.float32) for row in rows]
        return np.array([row['id'] for row in rows], dtype=np.int64), np.stack(vectors)

    def save_clusters(self, image_ids, labels, medoid_ids):
        with self.get_connection() as connection:
            connection.execute('UPDATE images SET is_medoid=0')
            connection.executemany(
                'UPDATE images SET cluster_id=? WHERE id=?',
                [(int(label), int(image_id)) for image_id, label in zip(image_ids, labels)],
            )
            connection.executemany(
                'UPDATE images SET is_medoid=1 WHERE id=?',
                [(int(image_id),) for image_id in medoid_ids],
            )

    def load_cluster_data(self):
        with self.get_connection() as connection:
            members = connection.execute('SELECT id, cluster_id FROM images ORDER BY id').fetchall()
            medoids = connection.execute('''
                SELECT id, cluster_id, tp_blob FROM images
                WHERE is_medoid=1 ORDER BY cluster_id
            ''').fetchall()
        return members, medoids

    def get_statistics(self):
        with self.get_connection() as connection:
            total = connection.execute('SELECT COUNT(*) FROM images').fetchone()[0]
            unclustered = connection.execute('SELECT COUNT(*) FROM images WHERE cluster_id IS NULL').fetchone()[0]
            clusters = connection.execute('''
                SELECT cluster_id, COUNT(*) AS count FROM images
                WHERE cluster_id IS NOT NULL GROUP BY cluster_id ORDER BY cluster_id
            ''').fetchall()
        return dict(total_images=total, total_features=total, unclustered_images=unclustered,
                    cluster_counts=[dict(row) for row in clusters])

    def get_schema(self):
        with self.get_connection() as connection:
            rows = connection.execute("""
                SELECT sql FROM sqlite_master WHERE sql IS NOT NULL
                AND name NOT LIKE 'sqlite_%' ORDER BY type DESC, name
            """).fetchall()
        return ';\n\n'.join(row['sql'] for row in rows) + ';'
