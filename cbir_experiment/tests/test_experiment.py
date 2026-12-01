from pathlib import Path
import csv
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from load_data import CONFIG_COLUMNS, load_configurations, load_gallery, load_queries, load_grades
from features import preprocess_image, extract_feature, compute_similarities
from evaluate import prepare_reference, evaluate_scores
from run import run_experiment, prepare_similarities


def write_csv(path,rows,columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class MetricTests(unittest.TestCase):
    def score(self,grades,scores,eligible=None):
        grades=np.array([grades],np.int8)
        valid=np.ones_like(grades,bool) if eligible is None else np.array([eligible],bool)
        return evaluate_scores(np.array([scores],float),prepare_reference(grades,valid))

    def test_ideal_ranking(self):
        result=self.score([3,2,2,0,0],[5,4,3,2,1])
        self.assertEqual(result['ndcg_at_5'],1)
        self.assertEqual(result['precision_at_5'],.6)

    def test_exp2_gain_and_log_discount(self):
        result=self.score([3,2,2,0,0],[1,2,3,4,5])
        expected=(3/np.log2(4)+3/np.log2(5)+7/np.log2(6))/(7+3/np.log2(3)+3/np.log2(4))
        self.assertAlmostEqual(result['ndcg_at_5'],expected)

    def test_ideal_uses_all_gallery_images(self):
        result=self.score([0,0,0,0,0,3],[6,5,4,3,2,1])
        self.assertEqual(result['ndcg_at_5'],0)

    def test_self_match_is_removed_before_ranking(self):
        result=self.score([-1,3,2,0],[999,3,2,1],[False,True,True,True])
        self.assertEqual(result['ndcg_at_5'],1)
        self.assertEqual(result['precision_at_5'],.4)
        self.assertEqual(result['precision_at_20'],.1)

    def test_no_relevant_images_and_stable_ties(self):
        self.assertEqual(self.score([0,0,0],[3,2,1])['ndcg_at_5'],0)
        self.assertEqual(self.score([3,2,0],[1,1,1])['ndcg_at_5'],1)

    def test_missing_reference_or_nonfinite_score_rejected(self):
        with self.assertRaises(ValueError):
            self.score([3,-1,0],[3,2,1])
        with self.assertRaises(ValueError):
            self.score([3,2,0],[3,np.nan,1])


class DataAndPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.input=self.root/'input'
        self.gallery_dir=self.root/'gallery'
        self.gallery_dir.mkdir()
        for i in range(6):
            image=np.full((640,480,3),255,np.uint8)
            color=(30+i*20,50+i*15,95+i*12)
            cv2.rectangle(image,(220,50),(260,200),color,-1)
            cv2.rectangle(image,(180-i*3,180),(300+i*3,585),color,-1)
            cv2.rectangle(image,(195,320),(285,435),(220,225,230),-1)
            (self.gallery_dir/f'image{i}.jpg').write_bytes(cv2.imencode('.jpg',image)[1].tobytes())
        self.config=dict(zip(CONFIG_COLUMNS,['BASELINE',8,4,4,8,4,4,3,128,'2/3',.15,.35,.30,.20,'Gốc']))
        alternative={**self.config,'config_id':'SECOND','tp_slices':64,'lbp_fraction':'1/2'}
        write_csv(self.input/'configurations.csv',[self.config,alternative],CONFIG_COLUMNS)
        query_rows=[]
        for i in range(2):
            target=self.input/f'query_images/Q{i}.jpg'
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((self.gallery_dir/f'image{i}.jpg').read_bytes())
            query_rows.append({'query_id':f'Q{i}','source_type':'internal',
                               'image_path':f'query_images/Q{i}.jpg','exclude_filename':f'image{i}.jpg'})
        write_csv(self.input/'queries.csv',query_rows,['query_id','source_type','image_path','exclude_filename'])
        self.grade_rows=[{'query_id':f'Q{i}','candidate_filename':f'image{j}.jpg',
                          'grade':(i+j)%4,'assessor_type':'synthetic_test'}
                         for i in range(2) for j in range(6) if i!=j]
        self.save_grades(self.grade_rows)
        self.gallery=load_gallery(self.gallery_dir)
        self.queries=load_queries(self.input/'queries.csv',self.gallery)

    def tearDown(self):
        self.temp.cleanup()

    def save_grades(self,rows):
        write_csv(self.input/'grades.csv',rows,['query_id','candidate_filename','grade','assessor_type'])

    def test_missing_blank_duplicate_unknown_and_self_grades_rejected(self):
        cases=[self.grade_rows[:-1], [{**self.grade_rows[0],'grade':''}]+self.grade_rows[1:],
               self.grade_rows+[self.grade_rows[0]],
               [{**self.grade_rows[0],'candidate_filename':'unknown.jpg'}]+self.grade_rows[1:],
               self.grade_rows+[{'query_id':'Q0','candidate_filename':'image0.jpg','grade':3,'assessor_type':'synthetic_test'}]]
        for rows in cases:
            self.save_grades(rows)
            with self.assertRaises(ValueError):
                load_grades(self.input/'grades.csv',self.queries,self.gallery)

    def test_invalid_weight_sum_and_fraction_rejected(self):
        for changes in [{'w_gch':1},{'w_gch':-.15},{'lbp_fraction':'3/2'},{'tp_slices':0}]:
            write_csv(self.input/'configurations.csv',[{**self.config,**changes}],CONFIG_COLUMNS)
            with self.assertRaises(ValueError):
                load_configurations(self.input/'configurations.csv')

    def test_zero_weight_skips_unused_features(self):
        config={**self.config,'w_gch':0,'w_rch':0,'w_tp':1,'w_lbp':0}
        matrices=prepare_similarities([config],self.queries,self.gallery,log=lambda _:None)
        self.assertEqual(list(matrices),[('tp',(128,))])
        self.assertEqual(matrices[('tp',(128,))].shape,(2,6))

    def test_one_output_row_per_input_configuration_and_sorted_result(self):
        output=self.root/'output/summary.csv'
        ranked=run_experiment(self.input,self.gallery_dir,output,log=lambda _:None)
        self.assertEqual(len(ranked),2)
        self.assertEqual({r['config_id'] for r in ranked},{'BASELINE','SECOND'})
        self.assertGreaterEqual(ranked[0]['ndcg_at_5'],ranked[1]['ndcg_at_5'])
        with output.open(encoding='utf-8-sig',newline='') as file:
            rows=list(csv.DictReader(file))
        self.assertEqual([r['rank'] for r in rows],['1','2'])
        self.assertIn('lbp_fraction',rows[0])
        self.assertIn('w_tp',rows[0])
        self.assertEqual(list(output.parent.iterdir()),[output])

    def test_feature_dimensions_and_identity_similarity(self):
        prepared=preprocess_image(self.gallery[0]['path'])
        for name,params,size in [('gch',(12,4,4),192),('rch',(8,4,4,4),512),
                                 ('tp',(64,),64),('lbp',(1,2),256)]:
            vector=extract_feature(prepared,name,params)
            self.assertEqual(vector.shape,(size,))
            self.assertEqual(vector.dtype,np.float32)
            np.testing.assert_allclose(compute_similarities(name,params,vector,vector[None,:]),1,atol=1e-6)


if __name__=='__main__':
    unittest.main()
