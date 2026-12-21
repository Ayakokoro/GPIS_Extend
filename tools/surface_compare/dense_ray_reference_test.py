"""Run with python -B tools/surface_compare/dense_ray_reference_test.py."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import unittest

import numpy as np

import dense_ray_reference as ref


def profile(n=161):
    p = np.zeros((n,16))
    t = p[:,0] = np.linspace(0,1,n)
    p[:,1] = .5-t
    p[:,2:4] = [.01,.2]
    p[:,6] = -1.
    p[:,15] = 1.
    return p


def variable():
    p = profile(43)
    t = p[:,0]
    p[:,1] = .02-.11*t
    p[:,2] = .07-.04*t
    p[:,3] = .143+.51*t
    p[:,6] = -.11
    p[:,9] = -.04
    p[:,12] = .51
    return p


def covariance(t, a, s, b, ratio, base=.1):
    if ratio is None:
        return np.sqrt(2*a*b/(a*a+b*b))*np.exp(-(t-s)**2/(a*a+b*b))
    def mix(length):
        low = base*ratio**int(np.floor(np.log(length/base)/np.log(ratio)))
        f = (length-low)/(low*(ratio-1))
        return {low:(1-f)/np.hypot(1-f,f),low*ratio:f/np.hypot(1-f,f)}
    return sum(u*v*np.exp(-.5*((t-s)/x)**2)
               for x,u in mix(a).items() for y,v in mix(b).items() if abs(x-y)<1e-12)


class ContinuousReference(unittest.TestCase):
    def test_covariance_and_derivatives(self):
        p = variable()
        t, ell = p[:,0], p[:,3]
        for model,ratio in [('single',None),('mix25',2.5),('dyadic',2.)]:
            plan = ref._Plan(p,model,.1)
            gram = plan.value(np.eye(plan.size))
            z = np.random.default_rng(334).standard_normal((plan.size,1))
            rows = np.arange(len(t))
            value, ax, de = plan.jets(rows,np.repeat(z,len(t),axis=1))
            np.testing.assert_allclose(value,(gram@z)[:,0],atol=1.e-11)
            for i in (0,11,20,41):
                for j in (2,7,16,24,42):
                    def k(x,y):
                        return covariance(x,y,t[j],ell[j],ratio)
                    self.assertAlmostEqual(gram[i]@gram[j],k(t[i],ell[i]),places=11)
                    h=1.e-6
                    directional=(k(t[i]+h,ell[i])-k(t[i]-h,ell[i]))/(2*h)
                    width=(k(t[i],ell[i]+h)-k(t[i],ell[i]-h))/(2*h)
                    _,a,b=plan.jets(np.array([i]),gram[j,:,None])
                    self.assertAlmostEqual(a[0],directional,places=7)
                    self.assertAlmostEqual(b[0],width,places=7)

    def test_bounded_memory(self):
        from unittest.mock import patch
        p = variable()
        expected = ref.sample(p,256,2367)
        with patch.object(ref,'_CACHE_ENTRIES',0), patch.object(ref,'_TEMP_ENTRIES',512):
            actual = ref.sample(p,256,2367)
        for a,b in zip(expected[:3],actual[:3]):
            np.testing.assert_allclose(a,b,atol=1.e-11)

    def test_conditioning(self):
        p = variable()
        slope=.55
        for model in ['single','mix25','dyadic']:
            plan = ref._Plan(p,model,.1)
            obs, target = plan.birth(slope)
            np.testing.assert_allclose(obs@obs.T,np.eye(2),atol=1.e-12)
            z = np.random.default_rng(567).standard_normal((plan.size,32))
            z += obs.T@(target-obs@z)
            u, axial, width = plan.jets(np.zeros(32,dtype=int),z)
            np.testing.assert_allclose(p[0,1]+p[0,2]*u,0.,atol=1.e-12)
            total=p[0,6]+p[0,9]*u+p[0,2]*(axial+p[0,12]*width)
            np.testing.assert_allclose(total,slope,atol=1.e-12)
            hit,_,_,checks = ref.sample(p,256,678,model,.1,slope)
            self.assertTrue(np.all(hit>0))
            self.assertTrue(checks['conditioned'])

    def test_zero_amplitude(self):
        p=profile()
        p[:,2]=0.
        for direction in (1.,-1.):
            p[:,1]=direction*(p[:,0]-.5)
            p[:,6]=direction
            d,g,dc,_=ref.sample(p,36,38)
            np.testing.assert_allclose(d,.5)
            np.testing.assert_allclose(d,dc)
            np.testing.assert_allclose(g[:,2],direction)
        p[:,1]=1.
        p[:,6]=0.
        d,g,dc,_=ref.sample(p,80,50)
        self.assertTrue(np.isposinf(d).all() and np.isposinf(dc).all() and np.isnan(g).all())
        p[:,1]=p[:,0]
        p[:,6]=1.
        d,g,dc,_=ref.sample(p,64,51,start_derivative=1.)
        self.assertTrue(np.isposinf(d).all() and np.isposinf(dc).all())

    def test_gaussian_depth_and_transverse_law(self):
        # The deterministic slope is 20 times the noise derivative SD.
        # Return crossings are negligible, hence the depth is N(.5,.01^2).
        p=profile()
        d,g,dc,checks=ref.sample(p,8192,1001)
        self.assertEqual(checks['gradient_sign_mismatch'],0)
        self.assertLess(checks['covariance_check'],1e-10)
        self.assertLess(abs(d.mean()-.5),.0006)
        self.assertLess(abs(d.std()-.01),.00045)
        self.assertTrue(np.all(np.abs(g[:,:2].std(0)-.05)<.0025))
        self.assertTrue(np.all(g[:,2]<0.))
        self.assertLess(np.max(abs(d-dc)),.00015)


if __name__=='__main__':
    unittest.main()
