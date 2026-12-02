"""Kiểm tra cấu trúc CSDL gộp và cách tính chỉ số đánh giá."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database import WineDatabase
from cbir_config import validate_config
from build_database import build_database
from evaluate_system import ranking_metrics
from test_manual_update import sample_config, make_image


class DatabaseLayoutTests(unittest.TestCase):
    def test_manual_build_creates_only_images_and_cluster_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i in range(3):make_image(root / 'images' / f'{i}.jpg', i)
            config = validate_config(sample_config())
            build_database(root / 'images', root / 'wine.db', config, progress=lambda _: None)
            db = WineDatabase(root / 'wine.db', config, read_only=True)
            with db.get_connection() as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertEqual(tables, {'images'})
                plan = connection.execute('EXPLAIN QUERY PLAN SELECT tp_blob FROM images WHERE cluster_id IN (?)', (0,)).fetchall()
                self.assertTrue(any('idx_images_cluster' in row['detail'] for row in plan))
                self.assertEqual(connection.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertEqual(db.get_statistics()['total_images'], 3)
            members, medoids = db.load_cluster_data()
            self.assertEqual(len(members), 3)
            self.assertEqual(len(medoids), 3)
            self.assertEqual({row['cluster_id'] for row in medoids}, {0, 1, 2})
            self.assertEqual({p.name for p in root.iterdir()}, {'images', 'wine.db'})

    def test_representatives_use_existing_tp_and_are_unique_per_cluster(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i in range(4):make_image(root / 'images' / f'{i}.jpg', i)
            config = validate_config(sample_config())
            config['clustering']['n_clusters'] = 2
            build_database(root / 'images', root / 'wine.db', config, progress=lambda _: None)
            db = WineDatabase(root / 'wine.db', config)
            members, medoids = db.load_cluster_data()
            self.assertEqual(len(medoids), 2)
            with db.get_connection() as connection:
                for row in medoids:
                    stored = connection.execute('SELECT tp_blob FROM images WHERE id=?', (row['id'],)).fetchone()[0]
                    self.assertEqual(row['tp_blob'], stored)
                plan = connection.execute('EXPLAIN QUERY PLAN SELECT tp_blob FROM images WHERE is_medoid=1').fetchall()
                self.assertTrue(any('idx_images_medoid' in row['detail'] for row in plan))
                import sqlite3
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute('UPDATE images SET is_medoid=1')


class RankingEvaluationTests(unittest.TestCase):
    def test_missing_results_do_not_inflate_precision_or_ideal_ranking(self):
        discount = 1 / np.log2(np.arange(2, 7))
        idcg = 7 + 3 * discount[1]
        result = ranking_metrics([2, 3], idcg, discount)
        self.assertAlmostEqual(result['ndcg_at_5'], (3 + 7 * discount[1]) / idcg)
        self.assertEqual(result['precision_at_5'], 2 / 5)
        self.assertEqual(result['precision_at_20'], 2 / 20)

    def test_empty_results_and_zero_ideal_gain(self):
        result = ranking_metrics([], 0, 1 / np.log2(np.arange(2, 7)))
        self.assertTrue(all(value == 0 for value in result.values()))


if __name__ == '__main__':
    unittest.main()
