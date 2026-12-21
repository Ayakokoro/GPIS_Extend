"""Independent continuous 1D GP reference on a ray, with dense first crossings.

The normalized convolution filter is h(t,u)=(2/pi)^.25 exp(-z^2)/sqrt(ell),
z=(t-u)/ell(t). Integrate white noise on adaptive Gauss-Legendre panels,
separately from the ray mesh. The Gram of the rows tends to the SVLS kernel
sqrt(2*l1*l2/(l1^2+l2^2))*exp(-r^2/(l1^2+l2^2)). Mixed models instead use a
separate white noise for each absolute scale ID. No Lattice spline, support
taper, 3-sigma culling or sparse impulse approximation enters this reference.

All draws of a path share the same integration coefficients at all positions,
including derivatives. Normals follow the renderer's 1D transverse convention.
The dense mesh is finite. Inspect the supplied paired step-halving diagnostics.
"""
import math

import numpy as np

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(14)
_TAIL = 6.5
_CACHE_ENTRIES = 12_000_000
_TEMP_ENTRIES = 1_000_000
_FACTOR = (2.0 / np.pi) ** .25


def _panels(t, ell):
    """Subdivide only where a contributing Gaussian needs finer integration."""
    left, right = t - _TAIL * ell, t + _TAIL * ell
    a, b = np.array([left.min()]), np.array([right.max()])
    centers, radii = [], []
    for _ in range(60):
        # All candidate intervals are the same size at a given level.
        radius = (b[0] - a[0]) * .5
        if radius <= 0 or not np.isfinite(radius):
            raise ValueError('Nonpositive or nonfinite quadrature radius')
        fine = ell < radius
        starts = np.searchsorted(np.sort(left[fine]), b, side='left')
        stops = np.searchsorted(np.sort(right[fine]), a, side='right')
        split = starts > stops
        mid = (a + b) * .5
        centers.append(mid[~split])
        radii.append(np.full((~split).sum(), radius))
        if not split.any():
            break
        a, b = (np.column_stack((x[split], y[split])).ravel()
                for x, y in ((a, mid), (mid, b)))
    else:
        raise ValueError('Path scale range too wide for quadrature')
    c, h = np.concatenate(centers), np.concatenate(radii)
    order = c.argsort()
    nodes = c[order, None] + h[order, None] * _NODES
    root_weights = np.sqrt(h[order, None] * _WEIGHTS)
    return nodes.ravel(), root_weights.ravel()


def _layers(p, model, base):
    """Yield (absolute id, ell, d ell_basis / d ell, weight, d weight / d ell)."""
    ell = p[:, 3]
    if model == 'single':
        yield 0, ell, 1., np.ones_like(ell), np.zeros_like(ell)
        return
    if model not in ('mix25', 'dyadic') or not np.isfinite(base) or base <= 0:
        raise ValueError('Invalid multiresolution specification')
    ratio = 2.5 if model == 'mix25' else 2.
    level = np.log(ell / base) / np.log(ratio)
    near = np.abs(level - np.rint(level)) <= 16*np.finfo(float).eps*np.maximum(1, np.abs(level))
    # Use the outgoing derivative at a level crease.
    decreasing = (p[:, 10:13] * p[:, 13:16]).sum(axis=1) < 0
    low = np.where(near, np.rint(level) - decreasing, np.floor(level)).astype(int)
    lo = base * np.power(ratio, low)
    delta = lo * (ratio - 1)
    f = np.clip((ell - lo) / delta, 0., 1.)
    g = 1. - f
    den = np.hypot(g, f)
    scale = 1. / (delta * den**3)
    for i in np.union1d(low, low+1):
        w = np.where(low == i, g, np.where(low+1 == i, f, 0.)) / den
        dw = np.where(low == i, -f, np.where(low+1 == i, g, 0.)) * scale
        yield int(i), np.full_like(ell, base * ratio**int(i)), 0., w, dw


def _basis(nodes, weights, t, ell):
    z = (t[:, None] - nodes) / ell[:, None]
    unit = (_FACTOR / np.sqrt(ell))[:, None] * weights * np.exp(-z*z)
    return unit, z


class _Plan:
    """Block representations of value rows and on-demand derivative rows."""

    def __init__(self, p, model, base):
        self.profile = p
        self.model, self.base = model, base
        t = p[:, 0]
        self.blocks, self.tables = [], {}
        self.transverse = np.zeros(len(t))
        self.size = 0
        capacity = _CACHE_ENTRIES
        self.min_basis = np.inf
        check = np.zeros((len(t), 3))
        for key, ell, variable, w, dw in _layers(p, model, base):
            active = (w != 0) | ((dw != 0) & (p[:, 10:13] != 0).any(axis=1))
            if not active.any():
                continue
            self.min_basis = min(self.min_basis, float(ell[active].min()))
            nodes, weights = _panels(t[active], ell[active])
            offset = self.size
            self.size += len(nodes)
            self.transverse += (w / ell)**2
            self.tables[key] = (nodes, weights, offset)
            rows = np.flatnonzero(active)
            low = np.searchsorted(nodes, t[rows] - _TAIL*ell[rows])
            high = np.searchsorted(nodes, t[rows] + _TAIL*ell[rows])
            # Limit temporary memory on long rays with narrow kernels.
            i = 0
            while i < len(rows):
                j = min(i + 96, len(rows))
                while True:
                    lo, hi = low[i:j].min(), high[i:j].max()
                    if j-i <= 1 or (hi-lo <= max(256, 2*(high[i]-low[i]))
                                    and (j-i)*(hi-lo) <= _TEMP_ENTRIES):
                        break
                    j = i + (j-i)//2
                r = rows[i:j]
                u, z = _basis(nodes[lo:hi], weights[lo:hi], t[r], ell[r])
                check[r, 0] += w[r]**2 * (u*u).sum(1)
                check[r, 1] += w[r]**2 * ((2*z*u)**2).sum(1)
                check[r, 2] += w[r]**2 * (((2*z*z-.5)*u)**2).sum(1)
                target = slice(r[0], r[-1]+1) if r[-1]-r[0] == len(r)-1 else r
                # A broad filter can touch many small panels if nearby
                # lengths vary abruptly. Recompute such rows after the
                # cache fills instead of building a dense global matrix.
                if u.size <= capacity:
                    basis = w[r, None]*u
                    capacity -= u.size
                else:
                    basis = (nodes[lo:hi], weights[lo:hi], t[r], ell[r], w[r, None])
                self.blocks.append((target, slice(offset+lo, offset+hi), basis))
                i = j
        # Unit value and dimensionless derivatives in t and in width.
        self.error = float(np.abs(check - [1., 1., .5]).max())
        if self.error > 2.e-9:
            raise ArithmeticError(f'Continuous filter quadrature failed ({self.error:g})')
        self.transverse = p[:, 2] * np.sqrt(self.transverse)

    def value(self, coefficients):
        out = np.zeros((len(self.profile), coefficients.shape[1]))
        for rows, cols, basis in self.blocks:
            if isinstance(basis, tuple):
                nodes, weights, t, ell, w = basis
                basis = w * _basis(nodes, weights, t, ell)[0]
            out[rows] += basis @ coefficients[cols]
        return out

    def jets(self, rows, coefficients):
        """Three partials of a unit realization. Evaluate at given mesh indices."""
        p = self.profile[rows]
        unit, advance, width = np.zeros((3, len(p)))
        for key, ell, variable, w, dw in _layers(p, self.model, self.base):
            if key not in self.tables:
                continue
            nodes, weights, offset = self.tables[key]
            ids = np.flatnonzero((w != 0) | (dw != 0))
            indices = np.argsort(rows[ids])
            j = 0
            while j < len(indices):
                r = ids[indices[j:j+128]]
                t, l = p[r, 0], ell[r]
                left = np.searchsorted(nodes, t - _TAIL*l)
                right = np.searchsorted(nodes, t + _TAIL*l)
                # Gather only each hit's own coefficients, even for a batch
                # spanning many thousands of correlation lengths.
                n = max(1, _TEMP_ENTRIES // max(1, (right-left).max()))
                r, t, l, left, right = r[:n], t[:n], l[:n], left[:n], right[:n]
                j += len(r)
                idx = left[:, None] + np.arange((right-left).max())
                valid = idx < right[:, None]
                np.minimum(idx, len(nodes)-1, out=idx)
                u, z = _basis(nodes[idx], weights[idx], t, l)
                u *= valid * coefficients[offset+idx, r[:, None]]
                v = u.sum(1)
                unit[r] += w[r]*v
                advance[r] -= (2*w[r]/l) * (z*u).sum(1)
                width[r] += dw[r]*v
                if variable:
                    width[r] += (w[r]/l)*((2*z*z-.5)*u).sum(1)
        return unit, advance, width

    def birth(self, slope):
        """Linear observations in coefficient space, orthogonalized in order."""
        p = self.profile[:1]
        row = p[0]
        d = row[13:16]
        sigma = row[2]
        a, b = np.zeros((2, self.size))
        for key, ell, variable, w, dw in _layers(p, self.model, self.base):
            if key not in self.tables:
                continue
            nodes, weights, offset = self.tables[key]
            u, z = _basis(nodes, weights, p[:, 0], ell)
            s = slice(offset, offset+len(nodes))
            a[s] = w[0]*u[0]
            width = dw[0]*u[0] + variable*a[s]*(2*z[0]**2-.5)/ell[0]
            b[s] = -2*a[s]*z[0]/ell[0] + (row[10:13] @ d)*width
        da = row[7:10] @ d
        v = slope - row[4:7] @ d
        if sigma == 0:
            if abs(row[1]) > 1.e-6 or (da == 0 and abs(v)>1.e-6*max(1.,abs(slope))):
                raise ValueError('Inconsistent deterministic birth constraints')
            if da == 0:
                return np.empty((0, self.size)), np.empty((0, 1))
            an = np.linalg.norm(a)
            return (a/an)[None, :], np.array([[v/da/an]])
        value = -row[1]/sigma
        db = (v-da*value)/sigma
        projection = (a@b)/(a@a)
        b -= projection*a
        db -= projection*value
        an, bn = np.linalg.norm(a), np.linalg.norm(b)
        return np.stack((a/an, b/bn)), np.array([[value/an], [db/bn]])


def _cross(t, f, initial):
    # Treat the launch zero of a Renewal+ ray as exterior on its right.
    positive = f[0] >= 0
    crossed = (f[1:] < 0) == positive
    paths = np.flatnonzero(crossed.any(axis=0))
    left = crossed[:, paths].argmax(axis=0)
    a, b = f[left, paths], f[left+1, paths]
    fraction = a/(a-b)
    if initial is not None:
        # For an unresolved immediate return, fit the parabola through both
        # values with the prescribed launch derivative. Its second root is
        # nonzero even when the dense grid's first interior value is negative.
        first = left == 0
        rise = initial * (t[1]-t[0])
        fraction[first] = rise/(rise-b[first])
    out = np.full(f.shape[1], np.inf)
    out[paths] = t[left] + fraction*(t[left+1]-t[left])
    return out, paths, left, fraction


def _gradients(plan, z, paths, left, fraction, rng):
    """Evaluate the continuous derivative on the same sample near its root."""
    def endpoint(rows):
        p = plan.profile[rows]
        unit, advance, width = plan.jets(rows, z)
        g = p[:, 4:7] + p[:, 7:10]*unit[:, None]
        g += p[:, 2, None]*(p[:, 10:13]*width[:, None] + p[:, 13:16]*advance[:, None])
        return g
    # Linear interpolation between analytic endpoint jets keeps the reference
    # independent of the production cubic reconstruction.
    g = (1-fraction[:, None])*endpoint(left) + fraction[:, None]*endpoint(left+1)
    sd = (1-fraction)*plan.transverse[left] + fraction*plan.transverse[left+1]
    r = rng.standard_normal((len(paths), 3))
    d = plan.profile[0, 13:16]
    r -= (r @ d)[:, None]*d
    return g + sd[:, None]*r


def _convergence(fine, coarse):
    hf, hc = np.isfinite(fine), np.isfinite(coarse)
    both = hf & hc
    change = np.abs(fine[both]-coarse[both])
    a, b = np.sort(fine[hf]), np.sort(coarse[hc])
    x = np.union1d(a,b)
    d = np.searchsorted(a,x,'right')-np.searchsorted(b,x,'right')
    return dict(fine_hits=int(hf.sum()), coarse_hits=int(hc.sum()),
                fine_only_hits=int((hf & ~hc).sum()), coarse_only_hits=int((hc & ~hf).sum()),
                max_empirical_cdf_change=float(np.abs(d).max(initial=0)/len(fine)),
                median_abs_change_both_hit=float(np.median(change)) if both.any() else None,
                p99_abs_change_both_hit=float(np.quantile(change,.99)) if both.any() else None)


def sample(profile, samples, seed, model='single', base_ell=1., start_derivative=None):
    """Return fine distances, raw gradients, paired coarse distances and checks.

    Columns: t, mu, sigma, ell, grad_mu.xyz, grad_sigma.xyz, grad_ell.xyz,
    direction.xyz. Supply an odd number of uniformly spaced points starting at
    zero, in world units. 'single' also handles stationary SE. 'mix25' and
    'dyadic' use base_ell as the anchor of their common scale ladder.
    A miss has distance +inf and NaN gradient. Rays starting inside have their
    first upward crossing retained. A specified positive outgoing derivative
    imposes F(0)=0 and F'(0)=start_derivative, with no extra exterior filtering.
    """
    p = np.array(profile, dtype=np.float64, copy=True)
    if (p.ndim != 2 or p.shape[1] != 16 or len(p)<3 or len(p)%2==0 or
            not np.isfinite(p).all() or np.min(p[:,2])<0 or np.min(p[:,3])<=0 or samples<1):
        raise ValueError('Invalid profile or sample count')
    if start_derivative is not None and not (np.isfinite(start_derivative) and start_derivative>0):
        raise ValueError('Require positive outgoing derivative')
    t, mu, sigma, ell = p[:, :4].T
    dt = t[1]-t[0]
    if abs(t[0])>1.e-12 or dt<=0 or not np.allclose(np.diff(t),dt,rtol=2.e-7,atol=1.e-13):
        raise ValueError('Expected uniform ray grid starting at zero')
    d = p[0, 13:16].copy()
    if abs(np.linalg.norm(d)-1) > 1.e-5 or not np.allclose(p[:,13:16],d):
        raise ValueError('Expected constant unit direction')
    p[:, 13:16] = d / np.linalg.norm(d)
    plan = _Plan(p,model,base_ell)
    initial = start_derivative
    if initial is not None:
        obs, target = plan.birth(initial)
    fine = np.empty(samples)
    coarse = np.empty_like(fine)
    grad = np.full((samples,3),np.nan)
    rs, transverse = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    batch = min(512,max(1,2_000_000//max(plan.size,len(t))))
    inside = 0
    wrong_sign = 0
    for begin in range(0,samples,batch):
        end = min(begin+batch, samples)
        z = rs.standard_normal((plan.size,end-begin))
        if initial is not None and len(obs):
            z += obs.T @ (target - obs @ z)
        f = plan.value(z)
        f *= sigma[:,None]
        f += mu[:,None]
        if initial is not None:
            f[0] = 0.
        if not np.isfinite(f).all():
            raise FloatingPointError('Nonfinite dense reference sample')
        inside += int((f[0]<0).sum())
        distance, ids, left, frac = _cross(t,f,initial)
        fine[begin:end] = distance
        coarse[begin:end] = _cross(t[::2],f[::2],initial)[0]
        if len(ids):
            g = _gradients(plan,z[:,ids],ids,left,frac,transverse)
            wrong_sign += int(np.sum((g @ d)*(np.where(f[0,ids]<0,-1.,1.)) > 0))
            if not np.isfinite(g).all():
                raise FloatingPointError('Nonfinite reference normal')
            grad[begin+ids] = g
    checks = _convergence(fine,coarse)
    checks.update(mesh_step=float(dt), coarse_step=float(2*dt), grid_points=len(t),
                  max_step_in_ell=float(dt/ell.min()), max_step_in_basis=float(dt/plan.min_basis),
                  covariance_check=plan.error,
                  quadrature_nodes=plan.size, initially_inside=inside,
                  gradient_sign_mismatch=wrong_sign, conditioned=initial is not None,
                  model=model, base_ell=float(base_ell))
    return fine, grad, coarse, checks
