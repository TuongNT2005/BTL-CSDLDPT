"""Kiểm tra tự đồng bộ trên kho ảnh tạm; không sửa config/ảnh/CSDL thật."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir_config import load_config, validate_config, feature_dimensions, feature_signature
from database import WineDatabase
from feature_extractor import extract_all_features
from search_engine import WineSearchEngine


def sample_config():
    return {'name': 'test', 'preprocessing': {'white_threshold': 240, 'close_kernel': 7},
            'features': {'gch': {'hsv_bins': [8,4,4]}, 'rch': {'hsv_bins': [8,4,4], 'regions': 3},
                         'tp': {'slices': 64}, 'lbp': {'lower_fraction': [2,3]}},
            'weights': {'gch': .1, 'rch': .1, 'tp': .4, 'lbp': .4}, 'search': {'top_k': 5}}


def make_image(path, index):
    image = np.full((640,480,3), 255, np.uint8)
    cv2.rectangle(image, (220,50), (260,200), (20,40+index*20,80), -1)
    cv2.rectangle(image, (175-index*2,170), (305+index*2,590), (25+index*20,65,110), -1)
    cv2.rectangle(image, (190,320), (290,450), (210,220,230), -1)
    for y in range(335,440,13):
        cv2.line(image, (200,y), (280,y), (20,30,60), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode('.jpg', image)[1].tobytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ConfigurationTests(unittest.TestCase):
    def test_independent_gch_rch_dimensions(self):
        config = sample_config()
        config['features']['gch']['hsv_bins'] = [12,4,4]
        config['features']['rch']['regions'] = 4
        self.assertEqual(feature_dimensions(config), {'gch':192,'rch':512,'tp':64,'lbp':256})

    def test_reader_reloads_json_each_call(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'config.json'
            config = sample_config()
            path.write_text(json.dumps(config), encoding='utf-8')
            first = load_config(path)
            config['features']['tp']['slices'] = 128
            path.write_text(json.dumps(config), encoding='utf-8')
            self.assertEqual(first['features']['tp']['slices'], 64)
            self.assertEqual(load_config(path)['features']['tp']['slices'], 128)

    def test_zero_weights_bad_bins_and_bad_roi_are_rejected(self):
        bad = []
        config = sample_config(); config['weights']['gch'] = 0; bad.append(config)
        config = sample_config(); config['features']['gch']['hsv_bins'] = [181,4,4]; bad.append(config)
        config = sample_config(); config['features']['lbp']['lower_fraction'] = [3,2]; bad.append(config)
        config = sample_config(); config['preprocessing']['close_kernel'] = 4; bad.append(config)
        config = sample_config(); config['weights']['tp'] = float('nan'); bad.append(config)
        config = sample_config(); config['search']['top_k'] = 0; bad.append(config)
        for config in bad:
            with self.assertRaises(ValueError):
                validate_config(config)

    def test_invalid_json_reports_a_readable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'bad.json'; path.write_text('{bad}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Không đọc được cấu hình'):
                load_config(path)

    def test_weight_name_and_topk_do_not_change_feature_signature(self):
        config = sample_config(); changed = deepcopy(config)
        changed['name'] = 'new name'; changed['search']['top_k'] = 2
        changed['weights'] = {name:.25 for name in changed['weights']}
        self.assertEqual(feature_signature(config), feature_signature(changed))


class AutoSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root/'images'
        self.db_path = self.root/'wine.db'
        self.config = sample_config()
        for i in range(3):
            make_image(self.images/f'group/image{i}.jpg', i)

    def tearDown(self):
        self.temp.cleanup()

    def engine(self, config=None):
        return WineSearchEngine(self.db_path, config or self.config, self.images, progress=lambda _: None)

    def test_first_start_creates_database_then_reuses_it(self):
        first = self.engine()
        self.assertTrue(first.database_status['rebuilt'])
        self.assertEqual(len(first.metadata), 3)
        before = digest(self.db_path)
        second = self.engine()
        self.assertFalse(second.database_status['rebuilt'])
        self.assertEqual(digest(self.db_path), before)

    def test_weight_only_change_keeps_database_byte_identical(self):
        self.engine(); before = digest(self.db_path)
        config = deepcopy(self.config)
        config['name'] = 'other'; config['weights'] = {name:.25 for name in config['weights']}
        config['search']['top_k'] = 2
        second = self.engine(config)
        self.assertFalse(second.database_status['rebuilt'])
        self.assertEqual(digest(self.db_path), before)
        query = second.get_sample_features(item_id=second.metadata[0]['id'])
        self.assertEqual(len(second.search(query)['results']), 2)

    def test_gch_bins_change_does_not_change_rch_bins(self):
        self.engine()
        config = deepcopy(self.config); config['features']['gch']['hsv_bins'] = [12,4,4]
        second = self.engine(config)
        self.assertTrue(second.database_status['rebuilt'])
        self.assertEqual(second.matrices['gch'].shape, (3,192))
        self.assertEqual(second.matrices['rch'].shape, (3,384))

    def test_rch_region_change_rebuilds(self):
        self.engine()
        config = deepcopy(self.config); config['features']['rch']['regions'] = 4
        second = self.engine(config)
        self.assertTrue(second.database_status['rebuilt'])
        self.assertEqual(second.matrices['rch'].shape, (3,512))

    def test_tp_slice_change_rebuilds(self):
        self.engine()
        config = deepcopy(self.config); config['features']['tp']['slices'] = 128
        second = self.engine(config)
        self.assertTrue(second.database_status['rebuilt'])
        self.assertEqual(second.matrices['tp'].shape, (3,128))

    def test_lbp_roi_change_rebuilds_despite_same_dimension(self):
        first = self.engine()
        old_query = first.get_sample_features(item_id=first.metadata[0]['id'])
        config = deepcopy(self.config); config['features']['lbp']['lower_fraction'] = [1,2]
        second = self.engine(config)
        self.assertTrue(second.database_status['rebuilt'])
        self.assertEqual(second.matrices['lbp'].shape, first.matrices['lbp'].shape)
        self.assertFalse(np.array_equal(second.matrices['lbp'], first.matrices['lbp']))
        with self.assertRaisesRegex(ValueError, 'Vector query thuộc cấu hình khác'):
            second.search(old_query)

    def test_preprocessing_change_rebuilds(self):
        self.engine()
        config = deepcopy(self.config); config['preprocessing']['close_kernel'] = 5
        self.assertTrue(self.engine(config).database_status['rebuilt'])
        config['preprocessing']['white_threshold'] = 239
        self.assertTrue(self.engine(config).database_status['rebuilt'])

    def test_image_content_change_is_detected_even_when_mtime_is_unchanged(self):
        self.engine()
        path = self.images/'group/image0.jpg'; stat = path.stat()
        make_image(path, 4)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertTrue(self.engine().database_status['rebuilt'])

    def test_adding_and_removing_image_refreshes_records(self):
        self.engine()
        path = self.images/'group/new.jpg'; make_image(path, 4)
        self.assertEqual(len(self.engine().metadata), 4)
        path.unlink()
        self.assertEqual(len(self.engine().metadata), 3)

    def test_bad_config_cannot_modify_existing_database(self):
        self.engine(); before = digest(self.db_path)
        config = deepcopy(self.config); config['weights']['gch'] = 0
        with self.assertRaises(ValueError):
            self.engine(config)
        self.assertEqual(digest(self.db_path), before)

    def test_bad_image_during_rebuild_preserves_old_database(self):
        self.engine(); before = digest(self.db_path)
        (self.images/'group/broken.jpg').write_bytes(b'not a JPEG')
        with self.assertRaises(ValueError):
            self.engine()
        self.assertEqual(digest(self.db_path), before)

    def test_invalid_vector_in_database_is_rebuilt_automatically(self):
        first = self.engine()
        with first.db.get_connection() as connection:
            connection.execute('UPDATE features SET tp_blob=? WHERE image_id=1', (np.zeros(128,np.float32).tobytes(),))
        second = self.engine()
        self.assertTrue(second.database_status['rebuilt'])
        self.assertEqual(second.matrices['tp'].shape, (3,64))

    def test_old_database_without_settings_is_migrated_automatically(self):
        first = self.engine()
        with first.db.get_connection() as connection:
            connection.execute('DROP TABLE feature_settings')
        self.assertTrue(self.engine().database_status['rebuilt'])

    def test_stored_vectors_equal_fresh_extraction_and_self_is_excluded(self):
        engine = self.engine()
        for i, item in enumerate(engine.metadata):
            features = extract_all_features(Path(item['filepath']), self.config)
            for name in feature_dimensions(self.config):
                np.testing.assert_array_equal(features[name], engine.matrices[name][i])
            result = engine.search(features, exclude_id=item['id'], top_k=20)
            self.assertNotIn(item['id'], [row['id'] for row in result['results']])


if __name__ == '__main__':
    unittest.main()
