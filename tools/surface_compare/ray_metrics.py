"""Distribution errors for one fixed world-space flight.

The distance CDF retains the miss atom at +inf. Only W1 clips misses to the
far endpoint. Exclude failed draws from both denominators. Normal statistics
describe the conditional law given a finite hit and inward raw gradient.
"""
import numpy as np


def _directions(n):
    """Low-discrepancy quadrature of the uniform measure on S^2 and S^3.

    A direction and its antipode give the same projected Wasserstein distance,
    so cover a hemisphere. On S^2 use equal-height Fibonacci bands; on S^3 the
    squared radius of the first pair in Hopf coordinates is uniform on [0,1].
    """
    i = np.arange(n) + .5
    u = i / n
    a = 2*np.pi*(i * .6180339887498949 % 1)
    r = np.sqrt(1-u*u)
    s2 = np.column_stack((r*np.cos(a), r*np.sin(a), u))
    alpha = .7548776662466927
    a, b = np.pi*(i*alpha % 1), 2*np.pi*(i*alpha**2 % 1)
    s3 = np.column_stack((np.sqrt(u)*np.cos(a), np.sqrt(u)*np.sin(a),
                          np.sqrt(1-u)*np.cos(b), np.sqrt(1-u)*np.sin(b)))
    return s2, s3


_S2, _S3 = _directions(32)


def _ks(a, b):
    """Two-sided empirical KS, with tied values evaluated at the right edge."""
    def gap(x, y):
        return np.max(np.arange(1, x.size+1)/x.size - np.searchsorted(y, x, 'right')/y.size)
    return float(max(gap(a, b), gap(b, a)))


def _w1(a, b):
    """Mean exact empirical 1D W1 of sorted rows with possibly unequal sizes."""
    n, m = a.shape[-1], b.shape[-1]
    if n == m:
        return float(np.abs(a-b).mean())
    # Breakpoints of the empirical quantiles in integer units of 1/(nm).
    edges = np.union1d(np.arange(n+1, dtype=np.int64)*m,
                       np.arange(m+1, dtype=np.int64)*n)
    x, y = edges[:-1]//m, edges[:-1]//n
    diff = np.abs(np.take(a,x,axis=-1) - np.take(b,y,axis=-1))
    return float(np.sum(diff * (np.diff(edges)/(n*m)), axis=-1).mean())


def _sliced(a, b, directions):
    def project(x):
        values = np.einsum('ik,jk->ij', directions, x)
        values.sort(axis=1)
        return values
    return _w1(project(a), project(b))


def compare(ray, dist, grad, ref_dist, ref_grad):
    """Report first-flight and raw-gradient distribution errors as JSON scalars.

    Supply absolute distances measured from the ray origin, +inf for misses,
    NaN for failures. The interval is [ray['near'], ray['length']]. Positive
    hit_delta means a higher hit rate in the candidate than the reference.
    Sliced W1 uses 32 fixed projections per dimension. Gradients must have
    shape (number of samples, 3); use NaNs for unavailable gradients.
    """
    near, far = float(ray['near']), float(ray['length'])
    d = np.asarray(ray['direction'], dtype=np.float64)
    if not (np.isfinite(near) and np.isfinite(far) and far>near and d.shape==(3,)
            and np.isfinite(d).all() and np.linalg.norm(d)>0):
        raise ValueError('Expected a finite nonempty ray interval and nonzero direction')
    d = d/np.linalg.norm(d)

    def depth(t):
        return (np.clip(t, near, far)-near)/(far-near)

    def collect(t,g):
        t, g = np.asarray(t, dtype=np.float64), np.asarray(g, dtype=np.float64)
        if t.ndim != 1 or g.shape != (len(t),3):
            raise ValueError('Expected 1D distances and Nx3 gradients')
        hit = np.isfinite(t)
        ts = np.sort(t[hit | np.isposinf(t)])
        hits = int(hit.sum())
        valid = np.flatnonzero(hit & np.isfinite(g).all(axis=1))
        slope = np.einsum('ij,j->i',g[valid],d)
        incoming = slope<0
        idx, slope = valid[incoming], slope[incoming]
        g = g[idx]
        length = np.hypot(np.hypot(g[:,0],g[:,1]),g[:,2])
        unit = g/length[:,None]
        joint = np.column_stack((depth(t[idx]),unit))
        summary = dict(n=len(t),failed=len(t)-len(ts),hits=hits,
                       prob=hits/len(ts) if len(ts) else None,normal_n=len(idx))
        return summary,ts,joint,np.sort(-slope/length),np.sort(slope),np.sort(length)

    result,a,na,ca,sa,ga = collect(dist,grad)
    ref,b,nb,cb,sb,gb = collect(ref_dist,ref_grad)
    result.update(hit_delta=None,ks=None,w1=None,cos_ks=None,slope_ks=None,
                  norm_ks=None,normal_sw=None,joint_sw=None)
    if len(a) and len(b):
        result.update(hit_delta=result['prob']-ref['prob'],ks=_ks(a,b),w1=_w1(depth(a),depth(b)))
    if min(len(na),len(nb))>=32:
        result.update(cos_ks=_ks(ca,cb),slope_ks=_ks(sa,sb),norm_ks=_ks(ga,gb),
                      normal_sw=_sliced(na[:,1:],nb[:,1:],_S2),joint_sw=_sliced(na,nb,_S3))
    return result
