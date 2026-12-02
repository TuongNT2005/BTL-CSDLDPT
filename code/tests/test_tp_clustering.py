"""Kiểm tra phép đo dùng chung, K-Medoids, lọc cụm và đồng bộ chỉ mục."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir_config import validate_config
from tp_clustering import (tp_similarity, pairwise_tp_distances, fit_kmedoids,
                           locate_elbow, TPClusterIndex)
from database import WineDatabase
from test_manual_update import sample_config, make_image
from search_engine import WineSearchEngine
from build_database import build_database


class ClusteringTests(unittest.TestCase):
    def test_distance_is_exactly_one_minus_original_tp_similarity(self):
        vectors = np.array([[1, .5, .2], [.8, .4, .3], [.2, .3, 1]], dtype=np.float32)
        expected = 1 - np.minimum(vectors, vectors[0]).sum(axis=1) / np.maximum(vectors, vectors[0]).sum(axis=1)
        distances = pairwise_tp_distances(vectors)
        np.testing.assert_array_equal(distances[0], expected)
        np.testing.assert_array_equal(distances, distances.T)
        np.testing.assert_array_equal(np.diag(distances), np.zeros(3))
        np.testing.assert_array_equal(WineSearchEngine.calc_tp_similarity(vectors[0], vectors),
                                      tp_similarity(vectors[0], vectors))

    def test_one_cluster_chooses_the_minimum_total_distance(self):
        vectors = np.array([[1, .1], [.9, .2], [.8, .3], [.1, 1]], dtype=np.float32)
        distances = pairwise_tp_distances(vectors)
        model = fit_kmedoids(distances, 1)
        self.assertEqual(model.medoid_rows[0], np.argmin(distances.sum(axis=1)))
        self.assertAlmostEqual(model.cost, distances.sum(axis=1).min(), places=5)

    def test_identical_vectors_keep_k_nonempty_clusters(self):
        distances = pairwise_tp_distances(np.ones((8, 4), dtype=np.float32))
        model = fit_kmedoids(distances, 5)
        self.assertEqual(len(np.unique(model.medoid_rows)), 5)
        self.assertEqual(len(np.unique(model.labels)), 5)
        self.assertEqual(model.cost, 0)

    def test_seeded_result_and_assignment_are_reproducible(self):
        vectors = np.random.default_rng(7).uniform(.1, 1, (30, 5)).astype(np.float32)
        distances = pairwise_tp_distances(vectors)
        first = fit_kmedoids(distances, 4)
        second = fit_kmedoids(distances, 4)
        np.testing.assert_array_equal(first.medoid_rows, second.medoid_rows)
        np.testing.assert_array_equal(first.labels, second.labels)
        assigned = distances[np.arange(30), first.medoid_rows[first.labels]]
        np.testing.assert_allclose(assigned, distances[:, first.medoid_rows].min(axis=1))
        self.assertAlmostEqual(first.cost, assigned.sum(dtype=np.float64))

    def test_choose_nearest_prefix_rather_than_exact_size_combination(self):
        index = TPClusterIndex(np.arange(1, 131), np.repeat([0, 1, 2], [80, 30, 20]),
                               np.array([1, 81, 111]), np.array([[1, 1], [.8, .8], [.2, .2]]))
        self.assertEqual(index.select_clusters(np.array([1, 1]), 100), [0, 1])

    def test_exclusion_is_counted_before_minimum_budget(self):
        index = TPClusterIndex(np.arange(1, 111), np.repeat([0, 1], [100, 10]),
                               np.array([1, 101]), np.array([[1, 1], [.5, .5]]))
        self.assertEqual(index.select_clusters(np.ones(2), 100), [0])
        self.assertEqual(index.select_clusters(np.ones(2), 100, {1}), [0, 1])
        self.assertEqual(index.select_clusters(np.ones(2), 100, set(range(1, 111))), [])

    def test_elbow_and_ambiguous_curves(self):
        self.assertEqual(locate_elbow([2, 4, 6, 8], [100, 40, 30, 25])[0], 4)
        self.assertIsNone(locate_elbow([2, 4, 6, 8], [40, 30, 20, 10])[0])
        self.assertIsNone(locate_elbow([2, 4, 6, 8], [0, 0, 0, 0])[0])

    def test_invalid_tp_and_invalid_cluster_config_are_rejected(self):
        for vectors in (np.zeros((3, 2)), np.array([[1, -1]]), np.array([[1, np.nan]])):
            with self.assertRaises(ValueError):
                pairwise_tp_distances(vectors)
        config = validate_config(sample_config())
        changed = deepcopy(config)
        changed['clustering']['minimum_candidates'] = 25
        self.assertEqual(validate_config(changed)['clustering']['minimum_candidates'], 25)
        changed['clustering']['n_clusters'] = 0
        with self.assertRaises(ValueError):
            validate_config(changed)


class IndexIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / 'images' / 'Wine'
        self.images.mkdir(parents=True)
        for i in range(8):
            make_image(self.images / f'bottle_{i}.png', i)
        self.config = validate_config(sample_config())
        self.config['clustering'].update(n_clusters=3, minimum_candidates=2)
        self.db_path = self.root / 'wine.db'
        build_database(self.images.parent, self.db_path, self.config, progress=lambda _: None)

    def tearDown(self):
        self.temp.cleanup()

    def engine(self, config=None):
        return WineSearchEngine(self.db_path, config or self.config)

    def test_search_reads_only_selected_clusters_and_keeps_score_formula(self):
        engine = self.engine()
        sample = engine.get_sample_features(item_id=engine.metadata[0]['id'])
        self.assertNotIn('matrices', engine.__dict__)
        with patch.object(engine.db, 'load_all_features_matrix', wraps=engine.db.load_all_features_matrix) as read:
            result = engine.search(sample, top_k=2, exclude_id=sample['id'])
        self.assertTrue(all(call.kwargs.get('cluster_ids') is not None for call in read.call_args_list))
        self.assertGreaterEqual(result['candidate_count'], 2)
        self.assertNotIn(sample['id'], [row['id'] for row in result['results']])
        for row in result['results']:
            expected = sum(self.config['weights'][name] * row[f'score_{name}'] for name in ('gch', 'rch', 'tp', 'lbp'))
            self.assertAlmostEqual(row['score_total'], expected, places=6)

    def test_threshold_and_weights_only_change_query_behavior(self):
        path = self.db_path
        old_bytes = path.read_bytes()
        changed = deepcopy(self.config)
        changed['clustering']['minimum_candidates'] = 5
        changed['weights'] = dict(gch=.25, rch=.25, tp=.25, lbp=.25)
        self.engine(changed)
        self.assertEqual(old_bytes, path.read_bytes())

    def test_broken_sql_membership_is_not_repaired_on_startup(self):
        writer = WineDatabase(self.db_path, self.config)
        with writer.get_connection() as connection:
            connection.execute('UPDATE images SET cluster_id=NULL')
        before = self.db_path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'cap_nhat_du_lieu.bat'):
            self.engine()
        self.assertEqual(self.db_path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
