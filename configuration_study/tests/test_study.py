from __future__ import annotations

from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cbir_study.bank import FeatureBank, all_variants
from cbir_study.common import StudyError, fingerprint, read_csv, read_json, write_csv, write_json
from cbir_study.config import STUDY_ROOT, dimension, load_profile, validate_feature, validate_weights, weight_grid
from cbir_study.data import eligible_matrix, load_grades, load_state, make_split, prepare, select_queries
from cbir_study.features import Prepared, extract, prepare_image, similarities, validate_vectors
from cbir_study.metrics import Evaluator
from cbir_study.tuning import evaluator_for, export_details, tune


def baseline():
    return load_profile(STUDY_ROOT / 'configs/baseline.json')


def bottle(path, index):
    image = Image.new('RGB', (480, 640), 'white')
    draw = ImageDraw.Draw(image)
    colors = ['#552224', '#224e32', '#b98e35', '#31566c', '#723b75', '#aa6242', '#354852', '#989236', '#226e76', '#954556']
    width = 70 + index * 5
    draw.rectangle((220, 45, 260, 170), fill=colors[index])
    draw.polygon([(220,150),(260,150),(240+width,240),(240+width,585),(240-width,585),(240-width,240)], fill=colors[index])
    draw.rectangle((240-width+8, 310 + index*3, 240+width-8, 450), fill='#e4dac2')
    for y in range(330, 430, 11+index):
        draw.line((240-width+15, y, 240+width-15, y), fill=colors[index], width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=94)


class MetricTests(unittest.TestCase):
    def evaluator(self, grades, eligible=None, ids=None):
        grades = np.array([grades], dtype=np.int8)
        eligible = np.array([eligible], bool) if eligible is not None else np.ones_like(grades, bool)
        return Evaluator(grades, eligible, ['Q'], ['external'], ids or [str(i) for i in range(grades.shape[1])])

    def test_ideal_and_reversed_graded_ranking(self):
        evaluator = self.evaluator([3, 2, 2, 0, 0])
        self.assertAlmostEqual(evaluator.evaluate(np.array([[5,4,3,2,1]]))['ndcg@5'], 1)
        expected = (3/np.log2(4) + 3/np.log2(5) + 7/np.log2(6)) / (7 + 3/np.log2(3) + 3/np.log2(4))
        self.assertAlmostEqual(evaluator.evaluate(np.array([[1,2,3,4,5]]))['ndcg@5'], expected)

    def test_idcg_uses_entire_gallery_not_retrieved_top_five(self):
        evaluator = self.evaluator([0,0,0,0,0,3])
        self.assertEqual(evaluator.evaluate(np.array([[6,5,4,3,2,1]]))['ndcg@5'], 0)
        self.assertEqual(evaluator.idcg[0], 7)

    def test_exclusion_happens_before_ranking_and_ideal(self):
        evaluator = self.evaluator([-1,3,2,0], [False,True,True,True])
        summary, per_query, top = evaluator.evaluate(np.array([[999,3,2,1]]), True)
        self.assertEqual(summary['ndcg@5'], 1)
        self.assertEqual([r['candidate_id'] for r in top], ['1','2','3'])
        self.assertEqual(summary['p@5'], 2/5)
        self.assertEqual(per_query[0]['max_possible_p@5'], 2/5)

    def test_ties_use_id_order(self):
        evaluator = self.evaluator([0,3,2], ids=['Z','A','B'])
        _, _, top = evaluator.evaluate(np.ones((1,3)), True)
        self.assertEqual([r['candidate_id'] for r in top], ['A','B','Z'])

    def test_zero_ideal_and_invalid_scores(self):
        evaluator = self.evaluator([0,0,0])
        summary = evaluator.evaluate(np.ones((1,3)))
        self.assertEqual(summary['ndcg@5'], 0)
        self.assertEqual(summary['zero_idcg_queries'], 1)
        with self.assertRaises(StudyError):
            evaluator.evaluate(np.array([[0,np.nan,1]]))

    def test_missing_reference_is_rejected(self):
        with self.assertRaises(StudyError):
            self.evaluator([3,-1,0])


class ConfigFeatureTests(unittest.TestCase):
    def test_tuning_can_recover_known_good_descriptor_variant(self):
        class FakeBank:
            impl_key = 'controlled_fixture'
            statistics = {}

            def ensure(self, variants):
                pass

            def scores(self, kind, params, queries):
                if kind == 'gch' and params['hsv_bins'][0] == 12:
                    return np.array([[6,5,4,3,2,1]], np.float32)
                return np.array([[1,2,3,4,5,6]], np.float32)

        profile = baseline()
        state = {'dataset_fingerprint':'fixture','split_fingerprint':'fixture',
                 'gallery':[{'candidate_id':str(i)} for i in range(6)]}
        search = {'features':{k:[p] for k,p in profile['features'].items()},
                  'weight_step':.5,'coordinate_rounds':1,'shortlist_per_feature':2}
        search['features']['gch'].append({'hsv_bins':[12,4,4]})
        with tempfile.TemporaryDirectory() as directory:
            result, metrics = tune(FakeBank(),state,[{'query_id':'Q','source_type':'external'}],
                                   np.array([[3,2,1,0,0,0]],np.int8), np.ones((1,6),bool),
                                   'synthetic_labels',profile,search,Path(directory),log=lambda _:None)
        self.assertEqual(metrics['ndcg@5'],1)
        self.assertEqual(result['features']['gch']['hsv_bins'],[12,4,4])
        self.assertGreater(result['weights']['gch'],0)

    def test_simplex_grid_has_286_unique_combinations(self):
        grid = list(weight_grid(.1))
        self.assertEqual(len(grid), 286)
        self.assertEqual(len({fingerprint(w) for w in grid}), 286)
        for weights in grid:
            self.assertAlmostEqual(sum(weights.values()), 1)
            self.assertTrue(all(v >= 0 for v in weights.values()))

    def test_bad_weight_grid_and_weights(self):
        for step in (0, .3, -.1, .001):
            with self.assertRaises(StudyError):
                list(weight_grid(step))
        for values in ([0,0,0,0], [-1,1,1,1], [np.nan,1,1,1]):
            with self.assertRaises(StudyError):
                validate_weights(dict(zip(('gch','rch','tp','lbp'), values)))

    def test_parameter_dimensions_and_rejections(self):
        self.assertEqual(dimension('rch', {'hsv_bins':[12,4,4], 'regions':4}), 768)
        for kind, params in [('tp', {'slices':0}), ('gch', {'hsv_bins':[181,4,4]}),
                             ('lbp', {'lower_fraction':[3,2]})]:
            with self.assertRaises(StudyError):
                validate_feature(kind, params)

    def test_rectangular_shape_normalization_and_histograms(self):
        image = np.full((640,480,3), 255, np.uint8)
        mask = np.zeros((640,480), np.uint8)
        mask[64:576, 200:280] = 1
        image[mask > 0] = (20,70,100)
        prepared = Prepared(image, mask, (200,64,279,575), cv2.cvtColor(image,cv2.COLOR_BGR2HSV),
                            cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
        for slices in (64,128,256):
            vector = extract('tp', {'slices':slices}, prepared)
            np.testing.assert_allclose(vector, 80/512, rtol=0, atol=1e-7)
        for regions in (2,3,4):
            params = {'hsv_bins':[8,4,4], 'regions':regions}
            vector = extract('rch', params, prepared)
            self.assertEqual(len(vector), 128*regions)
            np.testing.assert_allclose(vector.reshape(regions,-1).sum(axis=1), 1)
        vector = extract('lbp', {'lower_fraction':[2,3]}, prepared)
        self.assertEqual(vector[255], 1)

    def test_lbp_uses_roi_and_neighbors_inside_mask(self):
        image = np.full((640,480,3), 255, np.uint8)
        mask = np.zeros((640,480), np.uint8)
        mask[60:580,190:290] = 1
        yy, xx = np.indices((640,480))
        gray = np.where((xx+yy)%2, 0, 180).astype(np.uint8)
        gray[319:] = 80
        prepared = Prepared(image,mask,(190,60,289,579),image.copy(),gray)
        half = extract('lbp', {'lower_fraction':[1,2]}, prepared)
        two_thirds = extract('lbp', {'lower_fraction':[2,3]}, prepared)
        self.assertEqual(half[255], 1)
        self.assertFalse(np.array_equal(half,two_thirds))

    def test_similarity_identity_and_bad_vector(self):
        for kind in ('gch','lbp'):
            params = baseline()['features'][kind]
            vector = np.ones(dimension(kind, params),np.float32) / dimension(kind, params)
            np.testing.assert_allclose(similarities(kind,params,vector,vector[None,:]),1)
            with self.assertRaises(StudyError):
                validate_vectors(kind,params,np.zeros((1,len(vector)),np.float32))

    def test_empty_segmentation_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'white.jpg'
            Image.new('RGB',(480,640),'white').save(path)
            with self.assertRaises(StudyError):
                prepare_image(path,baseline()['preprocessing'])


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.project = Path(self.temporary.name)
        self.study = self.project/'configuration_study'
        for i in range(8):
            bottle(self.project/f'wine_images/group/item{i}.jpg',i)
        # Same original appears in root and a subfolder: it must remain one candidate.
        shutil.copy2(self.project/'wine_images/group/item0.jpg',self.project/'wine_images/item0.jpg')
        manifest = []
        for i in range(4):
            target = self.project/f'query_dataset_100/images/Q{i}.jpg'
            if i < 2:
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(self.project/f'wine_images/group/item{i}.jpg',target)
            else:
                bottle(target,6+i)
            manifest.append({'query_id':f'Q{i}','source_type':'internal' if i<2 else 'external',
                             'query_path':f'images/Q{i}.jpg'})
        write_csv(self.project/'query_dataset_100/queries.csv',manifest)
        self.ready = prepare(self.project,self.project/'query_dataset_100/queries.csv',
                             self.project/'wine_images',self.study,dev_fraction=.5)
        self.state = load_state(self.project,self.study)

    def tearDown(self):
        self.temporary.cleanup()

    def labels(self, only=None):
        """Synthetic references for test fixtures only; never label the real study."""
        rows = read_csv(self.study/'data/qrels_template.csv')
        selected = {q['query_id'] for q in select_queries(self.state,only or 'all')}
        for row in rows:
            row['grade'] = str(int(row['candidate_id'][-1],16)%4) if row['query_id'] in selected else ''
            row['assessor_type'] = 'synthetic_unit_test'
        path = self.study/'data/relevance.csv'
        write_csv(path,rows)
        return path

    def test_prepare_deduplicates_and_excludes_self(self):
        self.assertEqual(self.ready['gallery_count'],8)
        self.assertEqual(self.ready['required_labels']['all'],30)
        self.assertEqual(self.ready['required_labels']['dev'],15)
        self.assertEqual(self.ready['required_labels']['test'],15)
        self.assertEqual(len(read_csv(self.study/'data/qrels_template.csv')),30)
        self.assertEqual(prepare(self.project,self.project/'query_dataset_100/queries.csv',
                                 self.project/'wine_images',self.study,dev_fraction=.5),self.ready)

    def test_split_is_reproducible_and_group_safe(self):
        a = make_split(self.state['queries'],42,.5)
        self.assertEqual(a,make_split(self.state['queries'],42,.5))
        grouped = deepcopy(self.state['queries'])
        grouped.extend([{**grouped[0], 'query_id':'Q4'}, {**grouped[2], 'query_id':'Q5'}])
        result = {r['query_id']:r['split'] for r in make_split(grouped,42,.5)}
        self.assertEqual(result['Q0'],result['Q4'])
        self.assertEqual(result['Q2'],result['Q5'])

    def test_incomplete_grades_are_not_zero(self):
        with self.assertRaisesRegex(StudyError,'Thiếu 15/15'):
            load_grades(self.study/'data/qrels_template.csv',self.state,'dev')

    def test_cli_missing_grades_does_not_export_best_config(self):
        from cbir_study.cli import main
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            result = main(['tune','--project-root',str(self.project),
                           '--labels',str(self.study/'data/qrels_template.csv')])
        self.assertEqual(result,2)
        self.assertIn('Thiếu 15/15',errors.getvalue())
        self.assertFalse((self.study/'results/best_config.json').exists())

    def test_cli_tune_and_evaluate(self):
        from cbir_study.cli import main
        self.labels()
        profile = baseline()
        search = {'features':{k:[p] for k,p in profile['features'].items()},
                  'weight_step':.5,'coordinate_rounds':1,'shortlist_per_feature':2}
        search_path = self.project/'small_search.json'
        write_json(search_path,search)
        common = ['--project-root',str(self.project)]
        for arguments in (['status'], ['validate-labels','--split','all'],
                          ['tune','--search-space',str(search_path)], ['evaluate']):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(arguments+common),0)
        outputs = list((self.study/'results').glob('evaluation_test_*/metrics_test.json'))
        self.assertEqual(len(outputs),1)
        self.assertEqual(read_json(outputs[0])['metrics']['query_count'],2)

    def test_dev_never_uses_test_grade_values(self):
        path = self.labels('dev')
        before = load_grades(path,self.state,'dev')[-1]
        rows = read_csv(path)
        test_ids = {q['query_id'] for q in select_queries(self.state,'test')}
        for row in rows:
            if row['query_id'] in test_ids:
                row['grade'] = 'not a valid grade'
        write_csv(path,rows)
        self.assertEqual(load_grades(path,self.state,'dev')[-1],before)
        with self.assertRaises(StudyError):
            load_grades(path,self.state,'test')

    def test_duplicate_invalid_unknown_and_self_labels_fail(self):
        path = self.labels()
        original = read_csv(path)
        bad_cases = [original+[original[0]], [{**original[0],'grade':'4'}]+original[1:],
                     [{**original[0],'candidate_id':'unknown'}]+original[1:]]
        query = next(q for q in self.state['queries'] if q['exclude_id'])
        bad_cases.append(original+[{'query_id':query['query_id'],'candidate_id':query['exclude_id'],
                                   'grade':'3','assessor_type':'synthetic_unit_test','note':''}])
        for rows in bad_cases:
            write_csv(path,rows)
            with self.assertRaises(StudyError):
                load_grades(path,self.state,'all')

    def test_modified_image_and_modified_split_fail(self):
        target = self.project/self.state['gallery'][0]['path']
        target.write_bytes(target.read_bytes()+b'changed')
        with self.assertRaisesRegex(StudyError,'Ảnh đã thay đổi'):
            load_state(self.project,self.study)
        changed = deepcopy(self.state)
        changed['splits'][0]['split'] = 'other'
        write_json(self.study/'data/study_manifest.json',changed)
        with self.assertRaisesRegex(StudyError,'chia dev/test'):
            load_state(self.project,self.study,verify=False)

    def test_feature_cache_reuse_and_parameter_invalidation(self):
        profile = baseline()
        bank = FeatureBank(self.project,self.state,profile['preprocessing'],self.study/'cache',log=lambda _:None)
        bank.ensure(all_variants(profile))
        self.assertEqual(bank.statistics['unique_images'],10)
        another = FeatureBank(self.project,self.state,profile['preprocessing'],self.study/'cache',log=lambda _:None)
        another.ensure(all_variants(profile))
        self.assertEqual(another.statistics['feature_cache_hits'],4)
        for key in bank.matrices:
            np.testing.assert_array_equal(bank.matrices[key],another.matrices[key])
        self.assertNotEqual(bank.cache_key('tp',{'slices':64}),bank.cache_key('tp',{'slices':128}))
        changed_prep = {**profile['preprocessing'],'white_threshold':239}
        changed = FeatureBank(self.project,self.state,changed_prep,self.study/'cache',log=lambda _:None)
        self.assertNotEqual(bank.cache_key('tp',{'slices':128}),changed.cache_key('tp',{'slices':128}))

    def test_end_to_end_tuning_and_independent_test_evaluation(self):
        path = self.labels()
        queries, grades, eligible, label_key = load_grades(path,self.state,'dev')
        profile = baseline()
        search = {'features':{k:[p] for k,p in profile['features'].items()},
                  'weight_step':.5,'coordinate_rounds':1,'shortlist_per_feature':2}
        search['features']['gch'].append({'hsv_bins':[12,4,4]})
        search['features']['tp'].append({'slices':64})
        bank = FeatureBank(self.project,self.state,profile['preprocessing'],self.study/'cache',log=lambda _:None)
        result, metrics = tune(bank,self.state,queries,grades,eligible,label_key,profile,search,
                               self.study/'results','joint',log=lambda _:None)
        self.assertEqual(result['selection']['feature_combinations_searched'],4)
        self.assertTrue(0<=metrics['ndcg@5']<=1)
        self.assertTrue((self.study/'results/trials.csv').is_file())
        self.assertFalse(read_json(self.study/'results/run_dev.json')['read_test_grades'])
        test_queries, test_grades, test_eligible, _ = load_grades(path,self.state,'test')
        evaluator = evaluator_for(self.state,test_queries,test_grades,test_eligible)
        from cbir_study.bank import fuse
        scores = fuse({k:bank.scores(k,result['features'][k],test_queries) for k in profile['features']},result['weights'])
        independent = export_details(self.study/'results/test','test',evaluator,scores,{'split':'test'})
        self.assertEqual(independent['query_count'],2)
        # Test labels can change arbitrarily without changing any dev selection.
        rows = read_csv(path)
        test_ids = {q['query_id'] for q in test_queries}
        for row in rows:
            if row['query_id'] in test_ids:
                row['grade'] = 'broken test label'
        write_csv(path,rows)
        q2,g2,e2,l2 = load_grades(path,self.state,'dev')
        result2,_ = tune(bank,self.state,q2,g2,e2,l2,profile,search,self.study/'repeat','joint',log=lambda _:None)
        self.assertEqual(result,result2)
        fast,_ = tune(bank,self.state,q2,g2,e2,l2,profile,search,self.study/'fast','coordinate',log=lambda _:None)
        self.assertEqual(fast['selection']['mode'],'coordinate')


if __name__ == '__main__':
    unittest.main()
