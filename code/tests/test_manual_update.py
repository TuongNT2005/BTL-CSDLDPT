"""Kiểm tra cập nhật chủ động trên kho ảnh tạm; không sửa config/ảnh/CSDL thật."""
from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import unittest
import sqlite3
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir_config import load_config, validate_config, feature_dimensions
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



from build_database import build_database
from tp_clustering import fit_kmedoids


class ManualUpdateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / 'images'
        self.db_path = self.root / 'wine.db'
        self.config = validate_config(sample_config())
        self.config['clustering'].update(n_clusters=2, minimum_candidates=2, seed=0)
        for i in range(3):
            make_image(self.images / f'group/image{i}.jpg', i)

    def tearDown(self):
        self.temp.cleanup()

    def update(self, config=None):
        return build_database(self.images, self.db_path, config or self.config, progress=lambda _: None)

    def engine(self, config=None):
        return WineSearchEngine(self.db_path, config or self.config)

    def data_bytes(self):
        return self.db_path.read_bytes()

    def test_start_without_data_only_reports_manual_update(self):
        with self.assertRaisesRegex(ValueError, 'cap_nhat_du_lieu.bat'):
            self.engine()
        self.assertFalse(self.db_path.exists())

    def test_opening_and_searching_do_not_write_or_build(self):
        self.update()
        before = self.data_bytes()
        with patch('build_database.extract_all_features', side_effect=AssertionError('No extraction')):
            with patch('tp_clustering.fit_kmedoids', side_effect=AssertionError('No clustering')):
                engine = self.engine()
                sample = engine.get_sample_features(item_id=engine.metadata[0]['id'])
                result = engine.search(sample, exclude_id=sample['id'])
        self.assertNotIn(sample['id'], [row['id'] for row in result['results']])
        self.assertEqual(self.data_bytes(), before)
        with self.engine().db.get_connection() as connection:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute('UPDATE images SET cluster_id=0')

    def test_manual_update_always_recalculates_vectors_and_clusters(self):
        self.update()
        changed = deepcopy(self.config)
        changed['weights'] = dict(gch=.25, rch=.25, tp=.25, lbp=.25)
        with patch('build_database.extract_all_features', wraps=extract_all_features) as extract:
            with patch('tp_clustering.fit_kmedoids', wraps=fit_kmedoids) as fit:
                self.update(changed)
        self.assertEqual(extract.call_count, 3)
        self.assertEqual(fit.call_count, 1)

    def test_config_edits_do_not_trigger_comparison_or_rebuild(self):
        self.update()
        for name in ('gch', 'rch', 'tp', 'lbp', 'preprocessing'):
            before = self.data_bytes()
            changed = deepcopy(self.config)
            if name == 'gch':changed['features']['gch']['hsv_bins'] = [12,4,4]
            if name == 'rch':changed['features']['rch']['regions'] = 4
            if name == 'tp':changed['features']['tp']['slices'] = 128
            if name == 'lbp':changed['features']['lbp']['lower_fraction'] = [1,2]
            if name == 'preprocessing':changed['preprocessing']['white_threshold'] = 239
            self.assertEqual(len(self.engine(changed).metadata), 3)
            self.assertEqual(self.data_bytes(), before)
            self.update(changed)
            engine = self.engine(changed)
            for feature, size in feature_dimensions(changed).items():
                self.assertEqual(engine.matrices[feature].shape, (3, size))

    def test_changed_k_is_used_when_manually_rebuilding(self):
        self.update()
        before = self.data_bytes()
        changed = deepcopy(self.config)
        changed['clustering']['n_clusters'] = 3
        self.assertEqual(len(self.engine(changed).cluster_index.medoid_ids), 2)
        self.assertEqual(self.data_bytes(), before)
        self.update(changed)
        self.assertEqual(len(self.engine(changed).cluster_index.medoid_ids), 3)

    def test_gallery_changes_are_only_loaded_after_explicit_update(self):
        self.update()
        before = self.data_bytes()
        make_image(self.images / 'group/new.jpg', 4)
        self.assertEqual(len(self.engine().metadata), 3)
        self.assertEqual(self.data_bytes(), before)
        self.update()
        self.assertEqual(len(self.engine().metadata), 4)
        (self.images / 'group/image0.jpg').unlink()
        self.update()
        filenames = {row['filename'] for row in self.engine().metadata}
        self.assertEqual(filenames, {'image1.jpg', 'image2.jpg', 'new.jpg'})

    def test_bad_image_during_update_preserves_existing_database(self):
        self.update()
        before = self.data_bytes()
        (self.images / 'group/broken.jpg').write_bytes(b'not a JPEG')
        with self.assertRaises(FileNotFoundError):
            self.update()
        self.assertEqual(self.data_bytes(), before)

    def test_missing_representatives_reports_error_without_repairing_data(self):
        self.update()
        with WineDatabase(self.db_path, self.config).get_connection() as connection:
            connection.execute('UPDATE images SET is_medoid=0')
        before = self.db_path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'cap_nhat_du_lieu.bat'):
            self.engine()
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_disabled_clustering_uses_full_gallery_after_manual_update(self):
        changed = deepcopy(self.config)
        changed['clustering']['enabled'] = False
        self.update(changed)
        engine = self.engine(changed)
        self.assertIsNone(engine.cluster_index)
        sample = engine.get_sample_features(item_id=engine.metadata[0]['id'])
        result = engine.search(sample, exclude_id=sample['id'])
        self.assertEqual(result['candidate_count'], 2)

    def test_find_k_apply_only_changes_json_and_does_not_rebuild(self):
        self.update()
        before = self.data_bytes()
        config_path = self.root / 'config.json'
        config_path.write_text(json.dumps(self.config), encoding='utf-8')
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cbir_experiment'))
        import find_k
        with patch.object(find_k, 'K_VALUES', [1, 2, 3]):
            with patch.object(find_k, 'locate_elbow', return_value=(3, .2)):
                with patch('builtins.print'):
                    find_k.main(['--db', str(self.db_path), '--config', str(config_path),
                                 '--apply', '--seed', '0'])
        self.assertEqual(load_config(config_path)['clustering']['n_clusters'], 3)
        self.assertEqual(self.data_bytes(), before)


if __name__ == '__main__':
    unittest.main()
