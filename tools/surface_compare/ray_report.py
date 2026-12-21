"""Pool neither depths nor normals across rays. Compare each empirical law separately."""
import argparse
import csv
from pathlib import Path
from validate_rays import DEFAULT, read, save
import numpy as np
from ray_metrics import compare

METRICS=('ks','abs_hit_delta','w1','cos_ks','slope_ks','norm_ks','normal_sw','joint_sw')


def load_replay(out,method,rays,n):
    table={}
    with (out/(method+'.csv')).open(newline='') as f:
        records=csv.reader(f)
        if next(records,None)!=['ray','realization','distance','gx','gy','gz','status']:
            raise ValueError(f'Incorrect CSV header in {method}')
        for ray in rays:
            data=np.full((n,4),np.nan)
            rejected=0
            for i in range(n):
                name,idx,t,x,y,z,status=next(records)
                if name!=ray['name'] or int(idx)!=i:
                    raise ValueError(f'Unexpected sample in {method}: {name} {idx}')
                if status=='miss':
                    data[i,0]=np.inf
                elif status in ('hit','rejected'):
                    rejected+=int(status=='rejected')
                    data[i,0]=float(t)
                    if not ray['near']-1.e-6<=data[i,0]<=ray['length']+1.e-6:
                        raise ValueError('Out-of-range candidate')
                    if x:
                        data[i,1:]=float(x),float(y),float(z)
                elif status!='failed':
                    raise ValueError(status)
            table[ray['name']]=(data[:,0],data[:,1:],rejected)
        if next(records,None) is not None:
            raise ValueError('Extra samples')
    return table


def graphics(r,t,g):
    # Display only. Metrics use exact empirical CDFs and the original samples.
    d=np.array(r['direction'])
    d/=np.linalg.norm(d)
    n=len(t)-int(np.isnan(t).sum())
    finite=np.isfinite(t)
    hit=np.sort(t[finite])
    good=finite & np.isfinite(g).all(axis=1) & ((g@d)<0)
    gg=g[good]
    normal=gg/np.linalg.norm(gg,axis=1)[:,None]
    tangent=np.cross(d,np.eye(3)[np.argmin(abs(d))])
    tangent/=np.linalg.norm(tangent)
    u,v=normal@tangent,normal@np.cross(-d,tangent)
    hist=np.histogram2d(v,u,range=((-1,1),(-1,1)),bins=24)[0]
    def curve(x,s):
        if not len(x) or not s:
            return []
        ids=np.unique(np.rint(np.linspace(0,len(x)-1,257)).astype(int))
        return np.round(np.column_stack((np.sort(x)[ids],(ids+1)/s)),9).tolist()
    return dict(dist=curve(hit,n),cos=curve(-normal@d,len(normal)),
                hist=hist.astype(int).ravel().tolist(),nn=len(normal),phit=len(hit)/n if n else None)


def summary(rows):
    ans=[]
    for key in dict.fromkeys((r['target'],r['method']) for r in rows):
        group=[r for r in rows if (r['target'],r['method'])==key]
        v=dict(target=key[0],method=key[1],rays=len(group),failed=sum(r['failed'] for r in group),
               rejected=sum(r['rejected'] for r in group),samples=sum(r['n'] for r in group))
        for k in METRICS:
            valid=[r for r in group if r[k] is not None]
            vals=[r[k] for r in valid]
            v[k+'_count']=len(vals)
            weights=[r['weight'] for r in valid]
            v[k]=float(np.mean(vals)) if vals else None
            v[k+'_weighted']=float(np.average(vals,weights=weights)) if vals else None
            v[k+'_p90']=float(np.quantile(vals,.9)) if vals else None
        ans.append(v)
    return ans


def csvfile(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(out):
    spec=read(out/'rays.json')
    checks=read(out/'checks.json')
    rays,n=spec['rays'],spec['samples']
    replay={m:load_replay(out,m,rays,n) for m in spec['methods']}
    rows=[]
    assets=[]
    for r in rays:
        name=r['name']
        data={k:v[name] for k,v in replay.items()}
        ref={}
        for model in spec['models']:
            with np.load(out/'reference'/f'{name}-{model}.npz') as f:
                dist,g=f['dist'],f['grad']
            if len(dist)!=2*n:
                raise ValueError('Reference sample count mismatch')
            ref[model]=(dist[:n],g[:n])
            data['repeat_'+model]=(dist[n:],g[n:],0)
        item=dict(ray=r,plots={},scores=[],checks=[c for c in checks if c['ray']==name])
        for m,(d,g) in ref.items():
            item['plots']['ref_'+m]=graphics(r,d,g)
        for m,(t,g,rejected) in data.items():
            own=m.removeprefix('repeat_')
            if own.startswith(('sparse','bounded')):
                own='mix25' if 'mix25' in ref else 'single'
            item['plots'][m]=graphics(r,t,g)
            for target in dict.fromkeys([own,'single']):
                score=compare(r,t,g,*ref[target])
                value=score['hit_delta']
                row=dict(scene=out.name,ray=name,kind=r['kind'],conditioned=r['conditioned'],
                         medium=r['medium'],weight=r['population']/r['selected'],target=target,
                         method=m,rejected=rejected,abs_hit_delta=abs(value) if value is not None else None,
                         **score)
                item['scores'].append(row)
                rows.append(row)
        assets.append(item)
    totals=summary(rows)
    for row in totals:
        print(out.name,row['method'],'vs',row['target'],
              ' '.join(f'{k}={row[k]:.4g}' for k in ('ks','abs_hit_delta','w1','cos_ks','normal_sw')
                       if row[k] is not None),'failed',row['failed'],'rejected',row['rejected'])
    groups={'all':totals}
    for key,group in [('conditioned',[r for r in rows if r['conditioned']]),
                      ('free',[r for r in rows if not r['conditioned']])]+[
                        (k,[r for r in rows if r['kind']==k]) for k in ('primary','secondary','shadow')]:
        if group:
            groups[key]=summary(group)
    csvfile(out/'strata.csv',[dict(group=k,**v) for k,group in groups.items() for v in group])
    csvfile(out/'metrics.csv',rows)
    csvfile(out/'summary.csv',totals)
    save(out/'summary.json',totals)
    worst=max(checks,key=lambda c:c['max_empirical_cdf_change'])
    return dict(name=out.name,spec={k:v for k,v in spec.items() if k not in ('rays','source')},
                groups=groups,rays=assets,worst=worst,wrong=sum(c['gradient_sign_mismatch'] for c in checks),
                finehits=sum(c['fine_hits'] for c in checks),basis=max(c['max_step_in_basis'] for c in checks))


def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    parser.add_argument('scenes',nargs='+')
    parser.add_argument('--metrics-only',action='store_true')
    args=parser.parse_args()
    data=[measure(args.out/n) for n in args.scenes]
    if not args.metrics_only:
        template=Path(__file__).with_name('ray_report.html').read_text(encoding='utf8')
        payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
        report=template.replace('/*DATA*/',payload)
        if not (args.out/'convergence/index.html').exists():
            report=report.replace('<a href="convergence/index.html">01　受控协方差实验 ↗</a>','')
        (args.out/'index.html').write_text(report,encoding='utf8')


if __name__=='__main__':
    main()
