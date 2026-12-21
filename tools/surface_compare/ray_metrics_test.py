"""Run with python -B tools/surface_compare/ray_metrics_test.py."""
import json
import unittest

import numpy as np
from scipy.stats import wasserstein_distance

import ray_metrics as metrics


RAY = dict(direction=[0.,0.,1.],near=.25,length=1.25)


class DistributionMetrics(unittest.TestCase):
    def test_misses_and_failed(self):
        d = np.array([.25,.25,1.25,np.inf,np.nan])
        g = np.full((len(d),3),np.nan)
        result = metrics.compare(RAY,d,g,d[:2],g[:2])
        json.dumps(result,allow_nan=False)
        self.assertEqual(result['n'],5)
        self.assertEqual(result['failed'],1)
        self.assertEqual(result['hits'],3)
        self.assertEqual(result['hit_delta'],-.25)
        self.assertEqual(result['prob'],.75)
        self.assertEqual(result['ks'],.5)
        self.assertEqual(result['w1'],.5)
        self.assertIsNone(result['cos_ks'])
        # A hit exactly at the endpoint is distinct from a miss for KS.
        result = metrics.compare(RAY,d[2:3],g[:1],d[3:4],g[:1])
        self.assertEqual(result['ks'],1.)
        self.assertEqual(result['w1'],0.)
        result = metrics.compare(RAY,d[4:],g[:1],d,g)
        json.dumps(result,allow_nan=False)
        self.assertIsNone(result['prob'])
        self.assertIsNone(result['ks'])

    def test_conditional_normals_and_joint(self):
        d = np.repeat([.25,1.25],16)
        g = np.repeat([[1.,0.,-1.],[-1.,0.,-1.]],16,axis=0)
        result = metrics.compare(RAY,d,g,d,g[::-1])
        self.assertEqual(result['normal_n'],32)
        self.assertEqual(result['normal_sw'],0.)
        self.assertGreater(result['joint_sw'],.1)
        result = metrics.compare(RAY,d,g,d,2*g)
        self.assertEqual(result['cos_ks'],0.)
        self.assertEqual(result['norm_ks'],1.)
        self.assertEqual(result['slope_ks'],1.)
        g[0] *= -1
        result = metrics.compare(RAY,d,g,d,g)
        self.assertEqual(result['normal_n'],31)
        self.assertEqual(result['hits'],32)
        self.assertIsNone(result['joint_sw'])

    def test_unequal_sizes(self):
        rng = np.random.default_rng(785)
        a = rng.integers(0,100,size=(32,734))
        b = rng.integers(0,100,size=(32,154))
        exact = np.mean([wasserstein_distance(x,y) for x,y in zip(a,b)])
        self.assertAlmostEqual(metrics._w1(np.sort(a),np.sort(b)),exact,places=12)
        for directions in (metrics._S2,metrics._S3):
            np.testing.assert_allclose(np.linalg.norm(directions,axis=1),1.,atol=1e-14)


if __name__=='__main__':
    unittest.main()
