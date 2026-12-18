"""Run with -B from the project root. No file writes or fitting of new models."""
import ast
import inspect
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from estimation import bayes,estimate_em
import estimation
from analyze import call, classify, crossfit, folds, quality, threshold


class RecalibrationTests(unittest.TestCase):
    def test_identity(self):
        p = np.array([0.0,1e-11,0.2,0.5,0.85,1.0])
        for prior in (641/3135,444/634,0.25):
            np.testing.assert_array_equal(bayes(p,prior,prior),p)

    def test_invariant_ranks_including_ties(self):
        y = np.array([0,1,0,1,1,0,0,1,1])
        p = np.array([0,0.1,0.2,0.2,0.31,0.31,0.76,0.95,1.0])
        a = quality(y,p)
        for target in [641/3135,444/634,0.005,0.995]:
            q = bayes(p,0.33,target)
            self.assertTrue(np.all(np.sign(np.diff(q))==np.sign(np.diff(p))))
            b = quality(y,q)
            for key in ("auroc","auprc"):
                self.assertEqual(a[key],b[key])

    def test_em_has_no_label_input_or_file_io(self):
        self.assertEqual(list(inspect.signature(estimate_em).parameters),["scores","pi_train"])
        tree = ast.parse(inspect.getsource(estimation))
        self.assertFalse({n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
                         & {"y","gold","target_labels","labels","open","load","read","read_text","read_bytes"})
        p = np.array([0.8,0.8,0.8,0.2,0.2])
        with patch("builtins.open",side_effect=AssertionError("Estimator read a file")), \
             patch.object(Path,"open",side_effect=AssertionError("Estimator read a file")), \
             patch.object(np,"load",side_effect=AssertionError("Estimator loaded data")):
            q,info = estimate_em(p,0.5)
        self.assertAlmostEqual(info["pi_hat"],2/3,places=5)
        self.assertTrue(info["converged"])
        self.assertLess(info["final_step"],1e-7)
        with self.assertRaises(TypeError):
            estimate_em(p,0.5,labels=[0,0,1,1,1])

    def test_em_clips_and_caps(self):
        p = np.array([0,1,0.5,0.5])
        q,r = estimate_em(p,0.5)
        self.assertEqual(r["clipped"],2)
        np.testing.assert_allclose(q,[1e-6,1-1e-6,0.5,0.5])
        _,r = estimate_em(np.array([0.50001,0.50002]),0.5)
        self.assertEqual(r["iterations"],200)
        self.assertFalse(r["converged"])

    def test_threshold_ties(self):
        # At .8 and .3 F1 is 2/3, so choose .8.
        y=np.array([1,0,0,1])
        p=np.array([0.8,0.6,0.6,0.3])
        self.assertEqual(threshold(y,p,"f1"),0.8)
        y=np.array([1,1,1,1,1,0,0])
        p=np.array([0.9,0.8,0.7,0.7,0.5,0.7,0.1])
        self.assertEqual(threshold(y,p,"r80"),0.7)
        self.assertEqual(threshold(y,p,"r85"),0.5)
        self.assertEqual(threshold(y,p,"r90"),0.5)
        self.assertEqual(classify(y,p>=0.7)["fp"],1)

    def test_crossfit_excludes_held_out_fold(self):
        y = np.tile([0,1,0,0,1],20)
        ids = folds(y)
        p = np.linspace(0.02,0.98,len(y))
        for task in ("r80","r85","r90","f1"):
            pred,cuts = crossfit(y,p,ids,task)
            for f in range(5):
                alt=y.copy()
                alt[ids==f]=1-alt[ids==f]
                changed,c = crossfit(alt,p,ids,task)
                self.assertEqual(cuts[f],c[f])
                np.testing.assert_array_equal(pred[ids==f],changed[ids==f])

    def test_ece_boundaries_and_empty_predictions(self):
        y=np.array([0,1,1,0])
        p=np.array([0.09,0.1,0.99,1.0])
        self.assertAlmostEqual(quality(y,p)["ece"],(0.09+0.9+0.99)/4)
        r=classify(y,np.zeros(4,dtype=int))
        self.assertEqual((r["precision"],r["recall"],r["f1"],r["specificity"]),(0,0,0,1))


if __name__=="__main__":
    unittest.main()
