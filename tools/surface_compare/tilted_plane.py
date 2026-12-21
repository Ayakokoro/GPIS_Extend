"""Reproducible Tungsten CPU plane scenes and a parallel-ray phase experiment.

Build resample_sdf_mean and tilted_plane_probe in Release. Run this file with
--setup-only for ordinary pinhole scenes, or without flags for the measurement.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / 'build' / 'Release'
SCENE = ROOT / 'gpis-scenes' / 'tilted-plane'
OUT = ROOT / 'outputs' / 'tilted-plane'
ELL, SIGMA = 1/16, 1/160
MODES = {'fixed': (.5, False), 'random': (.5, True), 'sparse': (None, False),
         'coarse': (2, False), 'coarse-random': (2, True)}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def scene(mean, spacing):
    gp = dict(type='standard', covariance=dict(type='squared_exponential',
              sigma=SIGMA, lengthScale=ELL), mean=mean)
    m = dict(name='gp', gaussian_process=gp, max_bounces=64, correlation_context='renewal+')
    mat = dict(type='lambert', albedo=.8)
    if spacing is None:
        m.update(type='sparse_conv_noise', phase_function=dict(type='brdf', bsdf=mat),
                 sigma_a=0, sigma_s=1, density=1, step_size=ELL/32, min_step=8, seed=17429,
                 impulse_density=10, single_realization=False, intersect_method='gp_discrete',
                 normal_method='conditioned_gaussian', isotropic_3D_sampling=False,
                 **{'1D_sampling': True, '1D_sampling_scheme': 'uni', '1D_gradient_correlationXY': False})
    else:
        m.update(type='lattice_cubic_gpis', material=mat, lattice_spacing_in_ell=spacing,
                 kernel_radius_in_ell=3, geometry_pruning=False, lattice_adaptive_steps=0)
    # Pinhole preview includes the finite outline as a cue to the tilt.
    return dict(media=[m], camera=dict(type='pinhole',resolution=[1024,512],fov=28,
        reconstruction_filter='box', tonemap='filmic',
        transform=dict(position=[0,0,3],look_at=[0,0,0],up=[0,1,0])),
        primitives=[dict(name='plane',type='cube',int_medium='gp',
                         bsdf=dict(type='forward', albedo=1),
                         transform=dict(position=[0,0,0],scale=[1.25,.625,1])),
                    dict(name='key',type='quad',emission=55,bsdf=dict(type='null'),
                         transform=dict(position=[4,0,3],y_axis=[-.8,0,-.6],scale=[1,1,1])),
                    dict(type='infinite_sphere',emission=.015,bsdf=dict(type='null'))],
        integrator=dict(type='path_tracer',min_bounces=0,max_bounces=4,enable_light_sampling=True,
                        enable_volume_light_sampling=True,enable_consistency_checks=False,
                        enable_two_sided_shading=True,use_cuda_gpis=False,
                        independent_path_sampling=True,wavefront_gpis=False),
        renderer=dict(spp=32,spp_step=16,adaptive_sampling=False,stratified_sampler=False,
                      enable_resume_render=False,overwrite_output_files=True,
                      output_file='render.png',hdr_output_file='render.pfm'))


def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = scene(dict(type='linear', reference_point=[0,0,0], direction=[.5,0,1],scale=1), .5)
    source, field = OUT/'bake.json', SCENE/'plane.vdb'
    SCENE.mkdir(parents=True, exist_ok=True)
    if not field.exists():
        save(source, ref)
        with (OUT/'bake.log').open('wb') as log:
            subprocess.run([BIN/'resample_sdf_mean.exe', source, field, '0.0625'],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    meta = load(SCENE/'plane.vdb.json')
    if not source.exists() or load(source) != ref or meta['uniform_error']['value_max_abs']>1e-6:
        raise ValueError('Existing bake is incompatible with the plane fixture')
    mean = meta['baked_mean']
    mean['grid']['file'] = field.name
    files = {}
    for mode, (spacing, random_phase) in MODES.items():
        name = 'sparse' if spacing is None else 'lattice' if spacing==.5 else 'coarse'
        files[mode] = SCENE/f'{name}.json'
        if not random_phase:
            save(files[mode], scene(mean,spacing))
    return files


def run(args):
    files = setup()
    if args.setup_only:
        return
    dest = OUT/args.tag
    for name in args.modes:
        spec = dict(scene=files[name].as_posix(),random_phase=MODES[name][1],
                    width=args.width,height=args.height,spp=args.spp,
                    threads=args.threads,seed=args.seed)
        cfg = dest/f'{name}.json'
        save(cfg,spec)
        print('Tracing', name, flush=True)
        start = time.perf_counter()
        proc = subprocess.run([BIN/'tilted_plane_probe.exe',cfg,dest/f'{name}.bin'],
                              cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True)
        counts = json.loads(proc.stdout.strip().splitlines()[-1])
        save(dest/f'{name}-counts.json',counts)
        print(counts,flush=True)
        print(f'{name} completed in {time.perf_counter()-start:.2f} s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--setup-only',action='store_true')
    p.add_argument('--tag',default='main')
    p.add_argument('--modes',choices=list(MODES),nargs='+',default=list(MODES))
    p.add_argument('--width',type=int,default=1024)
    p.add_argument('--height',type=int,default=192)
    p.add_argument('--threads',type=int,default=24)
    p.add_argument('--spp',type=int,default=64)
    p.add_argument('--seed',type=int,default=41)
    run(p.parse_args())
