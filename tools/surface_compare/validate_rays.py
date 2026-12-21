"""Fixed-ray GP validation. Run from any directory. Never writes a film."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import zlib

for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np
from dense_ray_reference import sample
from bounded_ray_config import make_bounded

ROOT=Path(__file__).resolve().parents[2]
EXE=ROOT/'build/Release/scene_ray_validation.exe'
BOUNDED=ROOT/'build/bounded-gpis-release/Release/bounded_ray_validation.exe'
DEFAULT=ROOT/'outputs/gpis-validation'
MODELS=('single','mix25','dyadic')
sys.path.insert(0,str(ROOT/'tools'))
import benchmark_lattice_acceleration as assets


def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def absolute(obj,base):
    if isinstance(obj,list):
        return [absolute(x,base) for x in obj]
    if isinstance(obj,dict):
        return {k:absolute(v,base) for k,v in obj.items()}
    if isinstance(obj,str) and obj and '.' in obj and len(obj)<240:
        p=Path(obj)
        if not p.is_absolute() and (base/p).is_file():
            return (base/p).resolve().as_posix()
    return obj


def execute(out,*cmd):
    print(out.name,*(str(x) for x in cmd[:2]),flush=True)
    log=out/(Path(cmd[-1]).name+'.log')
    with log.open('wb') as f:
        r=subprocess.run([str(x) for x in cmd],cwd=out,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(log.read_bytes()[-1400:].decode(errors='replace')+f' ({r.returncode}) see {log}')


def source(path):
    scene=assets.read_scene(path)
    # Reuse the existing trilinear conversion for shipped sparse ensembles.
    # Only recognize the exact repository path, never rewrite an arbitrary GP.
    if not any(m.get('type')=='lattice_cubic_gpis' for m in scene.get('media',[])):
        cases=[k for k,v in assets.CASES.items() if not k.startswith('native-')
               and (ROOT/'gpis-scenes'/v).resolve()==path]
        if not cases:
            raise ValueError('Supply a lattice_cubic_gpis scene or a supported bundled ensemble')
        case=cases[0]
        cfg=argparse.Namespace(root=ROOT,dragon_mean=None,shaderball_mean=None,two_level=False)
        scene['media']=[assets.convert_medium(m,case,cfg) for m in scene['media']]
        print('Using trilinear Lattice conversion for',case,flush=True)
    scene=absolute(scene,path.parent)
    gp=[m for m in scene['media'] if m['type']=='lattice_cubic_gpis']
    if not gp or len(set(m.get('name','') for m in gp))!=len(gp):
        raise ValueError('Need uniquely named lattice_cubic_gpis media')
    scene.setdefault('integrator',{}).update(type='path_tracer',independent_path_sampling=True,
                               use_cuda_gpis=False,wavefront_gpis=False)
    return scene,gp


def select(capture,count,seed):
    # Stratify by medium, path role and birth law only; no hit probabilities,
    # radiance, random depths, normals or reference answers enter selection.
    groups=defaultdict(list)
    for f in capture['candidates']:
        groups[f['medium'],f['kind'],f['conditioned']].append(f)
    if not groups:
        raise ValueError('No replayable lattice segments. Check scene, camera and --paths.')
    if count<len(groups):
        raise ValueError(f'Use --rays >= {len(groups)} to include all observed strata')
    rng=np.random.default_rng(seed)
    keys=sorted(groups)
    rng.shuffle(keys)
    for g in groups.values():
        rng.shuffle(g)
    counts=dict.fromkeys(keys,0)
    for _ in range(count):
        eligible=[k for k in keys if counts[k]<len(groups[k])]
        if not eligible:
            break
        counts[min(eligible,key=counts.get)]+=1
    rays=[]
    for k in keys:
        for f in groups[k][:counts[k]]:
            rays.append(dict(f,name=f'r{len(rays):03}',population=len(groups[k]),selected=counts[k]))
    return rays


def lattice(media,model,spacing):
    result=deepcopy(media)
    for m in result:
        m.update(lattice_multiresolution=model!='single',lattice_dyadic=model=='dyadic',
                 lattice_spacing_in_ell=spacing,geometry_pruning=False,lattice_octree=False,
                 geometry_pruning_mode='conservative',lattice_node_sigma=0.,lattice_adaptive_steps=0)
        m.pop('multires_kernel_radius_in_ell',None)
        m['kernel_radius_in_ell']=3.
    return result


def sparse(media,step):
    result=[]
    for m in media:
        gp=deepcopy(m['gaussian_process'])
        gp['covariance']['multiResolutionGrid']=True
        result.append(dict(name=m.get('name',''),type='sparse_conv_noise',gaussian_process=gp,
            phase_function=dict(type='brdf',bsdf=m['material']),sigma_a=0.,sigma_s=1.,density=1.,
            correlation_context='renewal+',step_size=step,min_step=8,seed=17429,impulse_density=10.,
            single_realization=False,intersect_method='gp_discrete',normal_method='conditioned_gaussian',
            isotropic_3D_sampling=False,**{'1D_sampling':True,'1D_sampling_scheme':'uni',
                                        '1D_gradient_correlationXY':False}))
    return result


def prepare(out,path,opt,seed):
    scene,gp=source(path)
    save(out/'capture.json',scene)
    save(out/'paths.json',dict(seed=seed,paths=opt.paths,verify=16))
    execute(out,EXE,'capture','capture.json','paths.json','population.json')
    population=read(out/'population.json')
    rays=select(population,opt.rays,seed+1)
    for r in rays:
        if r['conditioned'] and r['near']!=0:
            # The production outward birth always tests from zero regardless of nearT.
            r['original_near']=r['near']
            r['near']=0.
    cov={m.get('name',''):m['gaussian_process']['covariance'] for m in gp}
    types={c['type'] for c in cov.values()}
    models=list(MODELS if types=={'proc_nonstationary'} else ('single',))
    methods=models.copy()
    if not opt.lattice_only and types.issubset({'proc_nonstationary','squared_exponential'}):
        methods.append('sparse')
        if not opt.no_bounded:
            methods.append('bounded')
    spec=dict(rays=rays,threads=opt.threads,samples=opt.samples,seed=seed+2,steps_per_ell=opt.density,
              max_intervals=opt.cap,models=models,methods=methods,step=opt.step,spacing=opt.spacing,
              paths=opt.paths,source=str(path),population=len(population['candidates']),
              excluded=population['excluded'],verified=population['verified'])
    save(out/'rays.json',spec)
    for model in models:
        cfg=deepcopy(scene)
        cfg['media']=[m for m in cfg['media'] if m['type']!='lattice_cubic_gpis']+lattice(gp,model,opt.spacing)
        save(out/(model+'.json'),cfg)
    if 'sparse' in methods:
        cfg=deepcopy(scene)
        cfg['media']=[m for m in cfg['media'] if m['type']!='lattice_cubic_gpis']+sparse(gp,opt.step)
        save(out/'sparse.json',cfg)
    if 'bounded' in methods:
        save(out/'bounded.json',make_bounded({'media':gp},opt.step))
    execute(out,EXE,'profile','single.json','rays.json','profiles.bin')
    print(f"{out.name}: {len(rays)}/{spec['population']} segments, excluded {spec['excluded']}",flush=True)


def profiles(out,rays):
    with (out/'profiles.bin').open('rb') as f:
        for r in rays:
            n=int(np.fromfile(f,dtype='<u4',count=1)[0])
            profile=np.fromfile(f,dtype='<f8',count=16*(n+1)).reshape(n+1,16)
            if not np.isclose(profile[-1,0],r['length']-r['near']):
                raise ValueError('Profile length mismatch')
            yield profile
        if f.read(1):
            raise ValueError('Unconsumed profile')


def reference(job):
    out,r,i,profile,c,model,n,seed=job
    base=c.get('cov',c).get('lengthScale',1.)
    if model=='dyadic':
        ls=c.get('ls',1.)
        base*=min(ls.get('min',1.),ls.get('max',500.)) if isinstance(ls,dict) else ls
    dist,g,coarse,check=sample(profile,2*n,[seed,i,MODELS.index(model)],model,base,r.get('start_derivative'))
    np.savez_compressed(out/'reference'/f"{r['name']}-{model}.npz",dist=dist+r['near'],
                        grad=g,coarse=coarse+r['near'])
    return dict(check,model=model,ray=r['name'],base_ell=base)


def dense(out,spec,workers):
    cov={m.get('name',''):m['gaussian_process']['covariance'] for m in read(out/'single.json')['media']
         if m['type']=='lattice_cubic_gpis'}
    (out/'reference').mkdir(exist_ok=True)
    jobs=((out,r,i,p,cov[r['medium']],model,spec['samples'],spec['seed']+11)
          for i,(r,p) in enumerate(zip(spec['rays'],profiles(out,spec['rays']))) for model in spec['models'])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks=list(pool.map(reference,jobs))
    save(out/'checks.json',checks)
    print('Reference checks',out.name,[(k,max(c[k] for c in checks))
          for k in ['max_step_in_basis','max_empirical_cdf_change','gradient_sign_mismatch']],flush=True)


def step_check(out,spec):
    """Vary only the native march step. Reuse the original rays and seed."""
    for m in ('bounded','sparse'):
        if m not in spec['methods']:
            continue
        config=read(out/(m+'.json'))
        for medium in config['media']:
            if medium['type'] in ('sparse_conv_noise','pratical_gaussian_process'):
                medium['step_size']=spec['step']/4
        key=m+'_fine'
        save(out/(key+'.json'),config)
        tool=[BOUNDED] if m.startswith('bounded') else [EXE,'replay']
        execute(out,*tool,key+'.json','rays.json',key+'.csv')
        if key not in spec['methods']:
            spec['methods'].append(key)
    save(out/'rays.json',spec)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--scene',action='append',required=True,metavar='LABEL=PATH')
    a.add_argument('--out',type=Path,default=DEFAULT)
    a.add_argument('--seed',type=int,default=172094)
    for key,val in dict(paths=512,rays=24,samples=2048,threads=12,workers=4,density=32,cap=24576).items():
        a.add_argument('--'+key,type=int,default=val)
    a.add_argument('--spacing',type=float,default=.5)
    a.add_argument('--step',type=float,default=.01)
    a.add_argument('--stage',choices=('all','prepare','dense','replay','step-check',*MODELS,'sparse','bounded'),default='all')
    a.add_argument('--lattice-only',action='store_true')
    a.add_argument('--no-bounded',action='store_true')
    opt=a.parse_args()
    if min(opt.samples,opt.rays,opt.paths,opt.workers,opt.threads,opt.density)<=0 or not (0<opt.spacing and 0<opt.step):
        a.error('Sample counts, spacing and step sizes must be positive')
    for arg in opt.scene:
        name,sep,path=arg.partition('=')
        if not sep or not name or Path(name).name!=name or name in ('.','..','convergence'):
            a.error('Expected a simple scene label followed by =PATH')
        out=opt.out.resolve()/name
        out.mkdir(parents=True,exist_ok=True)
        if opt.stage in ('all','prepare'):
            prepare(out,Path(path).resolve(),opt,opt.seed+zlib.crc32(name.encode())%10000000)
        spec=read(out/'rays.json')
        if opt.stage=='step-check':
            step_check(out,spec)
            continue
        if opt.stage in ('all','dense'):
            dense(out,spec,opt.workers)
        if opt.stage not in ('all','prepare','dense','replay') and opt.stage not in spec['methods']:
            a.error('Method unavailable in this scene')
        for m in spec['methods']:
            if opt.stage in ('all','replay',m):
                tool=[BOUNDED] if m.startswith('bounded') else [EXE,'replay']
                execute(out,*tool,m+'.json','rays.json',m+'.csv')


if __name__=='__main__':
    main()
