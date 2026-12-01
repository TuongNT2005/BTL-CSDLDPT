from pathlib import Path
import itertools
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ai_reference import fit_thresholds, predict, agreement
from cbir_study.common import StudyError


class AiReferenceTests(unittest.TestCase):
    def test_known_monotonic_example(self):
        scores=np.array([.1,.2,.4,.5,.7,.8,.9,.95])
        grades=np.array([0,0,1,1,2,2,3,3])
        thresholds=fit_thresholds(scores,grades)
        np.testing.assert_array_equal(predict(scores,thresholds),grades)
        self.assertEqual(agreement(grades,predict(scores,thresholds))['mean_absolute_error'],0)

    def test_dynamic_program_matches_bruteforce_ordinal_loss(self):
        scores=np.arange(8)/8
        grades=np.array([1,0,2,1,3,2,2,3])
        loss=lambda estimated: int(((estimated-grades)**2).sum())
        expected=min(loss(np.searchsorted(np.array([scores[b]-.001 for b in boundaries]),scores))
                     for boundaries in itertools.combinations(range(1,8),3))
        self.assertEqual(loss(predict(scores,fit_thresholds(scores,grades))),expected)

    def test_reject_missing_grade_and_nonfinite_similarity(self):
        for scores,grades in [([.1,.2,.3,.4],[0,1,1,2]),([.1,.2,np.nan,.4],[0,1,2,3])]:
            with self.assertRaises(StudyError):
                fit_thresholds(scores,grades)

    def test_equal_similarity_never_receives_different_predicted_labels(self):
        scores=np.array([.1,.2,.3,.3,.4,.5])
        grades=np.array([0,1,1,2,2,3])
        output=predict(scores,fit_thresholds(scores,grades))
        self.assertEqual(output[2],output[3])


if __name__=='__main__':
    unittest.main()
