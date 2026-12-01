"""Kiểm tra cấu hình C03451 và khả năng nhận diện vector/CSDL cũ."""
from pathlib import Path
from contextlib import redirect_stdout
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from cbir_config import FEATURE_DIMS, FEATURE_SIGNATURE, DEFAULT_WEIGHTS
from database import WineDatabase
from feature_extractor import extract_rch, extract_tp, extract_lbp
from preprocessor import get_bottle_regions
from build_database import build_database, CATEGORIES
from search_engine import WineSearchEngine


class ConfigTests(unittest.TestCase):
    def test_four_rch_bands_keep_individual_colors(self):
        mask = np.zeros((180, 100), np.uint8)
        mask[10:170, 20:80] = 1
        hsv = np.zeros((180, 100, 3), np.uint8)
        for index, hue in enumerate([0, 30, 60, 90]):
            hsv[10+index*40:50+index*40, 20:80] = (hue, 255, 200)
        rch = extract_rch(hsv, mask, (20, 10, 79, 169)).reshape(4, 128)
        np.testing.assert_array_equal(rch.argmax(axis=1), [15, 31, 47, 79])
        np.testing.assert_allclose(rch.sum(axis=1), 1)
        self.assertEqual(get_bottle_regions((20, 10, 79, 169))['boundaries'], [10, 50, 90, 130, 170])

    def test_tp_has_64_slices_and_height_normalization(self):
        mask = np.zeros((180, 100), np.uint8)
        mask[10:170, 20:80] = 1
        tp = extract_tp(mask, (20, 10, 79, 169))
        self.assertEqual(tp.shape, (64,))
        np.testing.assert_allclose(tp, 60/160)

    def test_lbp_uses_only_lower_half(self):
        mask = np.zeros((180, 100), np.uint8)
        mask[10:170, 20:80] = 1
        y, x = np.indices(mask.shape)
        gray = np.where((y+x) % 2, 0, 180).astype(np.uint8)
        gray[89:] = 80  # Nửa dưới và hàng láng giềng phía trên đều đồng nhất.
        histogram = extract_lbp(gray, mask, (20, 10, 79, 169))
        self.assertEqual(histogram[255], 1)

    def test_empty_database_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            db = WineDatabase(str(Path(directory)/'empty.db'))
            metadata, matrices = db.load_all_features_matrix()
            self.assertEqual(metadata, [])
            for name, size in FEATURE_DIMS.items():
                self.assertEqual(matrices[name].shape, (0, size))

    def test_same_dimensions_with_wrong_lbp_roi_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'wrong_roi.db'
            shutil.copy2(CODE_DIR/'wine_database.db', path)
            db = WineDatabase(str(path))
            config = json.loads(FEATURE_SIGNATURE)
            config['lbp_lower_fraction'] = [2, 3]
            with db.get_connection() as connection:
                connection.execute("UPDATE feature_settings SET value=? WHERE name='feature_config'",
                                   (json.dumps(config, sort_keys=True),))
            with self.assertRaisesRegex(ValueError, 'CSDL chưa dùng'):
                db.load_all_features_matrix()

    def test_old_vector_length_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'wrong_vector.db'
            shutil.copy2(CODE_DIR/'wine_database.db', path)
            db = WineDatabase(str(path))
            with db.get_connection() as connection:
                connection.execute('UPDATE features SET tp_blob=? WHERE image_id=(SELECT MIN(image_id) FROM features)',
                                   (np.zeros(128, np.float32).tobytes(),))
            with self.assertRaisesRegex(ValueError, 'Vector tp'):
                db.load_all_features_matrix()

    def test_failed_build_keeps_existing_database(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root/'existing.db'
            shutil.copy2(CODE_DIR/'wine_database.db', destination)
            original_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
            for category in CATEGORIES:
                (root/'images'/category).mkdir(parents=True)
            (root/'images/Champagne/broken.jpg').write_bytes(b'not a JPEG')
            with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                build_database(root/'images', destination)
            self.assertEqual(hashlib.sha256(destination.read_bytes()).hexdigest(), original_hash)

    def test_default_weights_self_exclusion_and_invalid_query(self):
        engine = WineSearchEngine(str(CODE_DIR/'wine_database.db'))
        self.assertEqual(DEFAULT_WEIGHTS, {'gch':0.0, 'rch':0.1, 'tp':0.7, 'lbp':0.2})
        query = engine.get_sample_features(item_id=engine.metadata[0]['id'])
        results = engine.search(query, top_k=20, exclude_id=query['id'])['results']
        self.assertEqual(len(results), 20)
        self.assertNotIn(query['id'], [row['id'] for row in results])
        with self.assertRaisesRegex(ValueError, 'Vector query tp'):
            engine.search({**query, 'tp':np.zeros(128, np.float32)})
        with self.assertRaises(ValueError):
            engine.search(query, weights={name:0 for name in FEATURE_DIMS})


if __name__ == '__main__':
    unittest.main()
