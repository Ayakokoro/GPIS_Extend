"""Translate a lattice scene into a Bounded-GPIS mix-2.5 fixed-ray input.

Only media are needed by bounded_ray_validation. The camera, meshes, BSDFs
and scattering phase functions play no role in a replay of fixed segments.
Resource paths in the input scene must already be absolute.
"""
from copy import deepcopy
from math import isfinite


def _scaled_field(field, scale, *, length):
    # Bounded's ConstantScalar does not report extrema. Use a constant ramp
    # so its SVLS validation and convolution radius see the true bounds.
    if isinstance(field, (int, float)):
        field = dict(type="noise", noise="bottom_top", min=field, max=field)
    if (not isinstance(field, dict) or field.get("type") != "noise"
            or field.get("noise", "bottom_top") not in ("bottom_top", "left_right")):
        raise ValueError("mix25 conversion supports constants and bottom_top/left_right ramps")
    # Lattice interpolates log(value + 1), with a fixed offset of 1. Bounded
    # reads a configurable offset. Scale it too to preserve the entire ramp.
    ramp = dict(type="noise", noise=field.get("noise", "bottom_top"),
                start=field.get("start", 0.), end=field.get("end", 1.),
                min=scale * field.get("min", 1.), max=scale * field.get("max", 500.),
                const=scale)
    low = min(ramp["min"], ramp["max"])
    if (not all(isfinite(ramp[k]) for k in ("start", "end", "min", "max", "const"))
            or ramp["start"] == ramp["end"] or low < 0 or (length and low == 0)
            or low + ramp["const"] <= 0):
        raise ValueError(f"invalid scaled GP ramp {ramp}")
    return ramp


def _covariance(cov):
    if cov["type"] == "proc_nonstationary":
        if "aniso" in cov:
            raise ValueError("spatial anisotropy is unsupported in Bounded's sparse 1D mode")
        base = cov["cov"]
        var, ls = cov.get("var", 1.), cov.get("ls", 1.)
    else:
        base, var, ls = cov, 1., 1.
    if (base["type"] != "squared_exponential" or base.get("useAnisoMtx", False)
            or base.get("aniso", 1) not in (1, [1, 1, 1])):
        raise ValueError("mix25 requires an isotropic squared-exponential base kernel")
    sigma, ell = base.get("sigma", 1.), base.get("lengthScale", 1.)
    if not (sigma > 0 and ell > 0 and isfinite(sigma) and isfinite(ell)):
        raise ValueError("expected finite positive base sigma and lengthScale")
    return dict(type="svls_squared_exponential", aniso=[1, 1, 1],
                sigma=_scaled_field(var, sigma, length=False),
                ls=_scaled_field(ls, ell, length=True),
                sparse_1d_mixing=True, sparse_1d_base_ell=ell)


def make_bounded(scene, step):
    """Return a new fixed-ray scene. Preserve GP means, names and medium order."""
    if not (isfinite(step) and step > 0):
        raise ValueError("step must be positive and finite")
    media = []
    for medium in scene["media"]:
        gp = medium.get("gaussian_process", {})
        if gp.get("type") != "standard":
            raise ValueError(f"{medium.get('name')}: expected a standard GP")
        process = dict(type="standard", id=0, mean=deepcopy(gp["mean"]),
                       covariance=_covariance(gp["covariance"]))
        media.append({
            "name": medium.get("name", ""), "type": "pratical_gaussian_process",
            "gaussian_process": process, "correlation_context": "goldfish",
            "sigma_s": 1., "sigma_a": 0., "density": 1.,
            "step_size": step, "impulse_per_cell": 10,
            "fast": True, "1d_noise": True, "fast_lb_skip": False,
            "fast_SVO": False, "enable_NEE": False, "single_realization": False,
        })
    if not media:
        raise ValueError("expected at least one GP medium")
    return {"media": media}
