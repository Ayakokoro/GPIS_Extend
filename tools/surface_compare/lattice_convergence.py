"""Controlled covariance and Gaussianity validation of the CPU lattice kernels.

With TUNGSTEN_BUILD_LATTICE_CUBIC_TESTS=ON:
  cmake --build build --config Release --target lattice_convergence
  python -B tools/surface_compare/lattice_convergence.py

For the optional stationary SE comparison build sparse_se_convergence
and pass --sparse. Use --reuse to replot saved samples.

Requires NumPy and SciPy. Plot generation is local, with no web dependencies.
"""
import argparse
import base64
import csv
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import zlib

import numpy as np
from scipy.special import erf, ndtr

ROOT = Path(__file__).resolve().parents[2]
MODELS = ['se', 'svls', 'mix25', 'mix2']
NAMES = ['Stationary SE', 'Variable length (SVLS)', 'Two levels, 2.5:1', 'Two levels, 2:1']
LABELS = ['平稳 SE', '变宽 SVLS', '双层 2.5 倍', '双层 2 倍']
H = [2., 1., .5, .25]
LAGS = np.array([0., .1, .5, 1., 2.])
P = .84


def width(x):
    t = np.minimum(x,8)
    a = 2*np.exp2(t/8)
    return a-1, np.where(x<8, a*(np.log(2)/8), 0.)


def weights(x, ratio):
    """Active weights and derivatives on the same absolute level IDs."""
    ell, d = width(x)
    levels = np.floor(np.log(ell)/math.log(ratio)).astype(int)
    low = ratio**levels
    f = (ell/low-1)/(ratio-1)
    g = 1-f
    norm = np.hypot(g,f)
    scale = d/(low*(ratio-1)*norm**3)
    return [(levels+j, w, dw) for j,w,dw in ((0,g/norm,-scale*f),(1,f/norm,scale*g))]


def target(model, x, y):
    """Untruncated covariance, dy, dx, dxdy of the appropriate continuous model."""
    r = y-x
    if model=='se':
        k = np.exp(-.5*r*r)
        return np.stack((k,-r*k,r*k,(1-r*r)*k), axis=-1)
    if model=='svls':
        a,da = width(x)
        b,db = width(y)
        scale = a*a+b*b
        k = np.sqrt(2*a*b/scale)*np.exp(-r*r/scale)
        # Product of Gaussian convolution kernels is Gaussian in the white
        # noise coordinate. Derivative factors are quadratics. Three-point
        # Gauss-Hermite is exact for the product (degree <= 4).
        m = (x*b*b+y*a*a)/scale
        sd = a*b/np.sqrt(2*scale)
        dx,dy,dxy = 0.,0.,0.
        for z,w in ((-math.sqrt(3),1/6),(0.,2/3),(math.sqrt(3),1/6)):
            u = m+sd*z
            p,q = (x-u)/a,(y-u)/b
            px = ((2*p*p-.5)*da-2*p)/a
            qy = ((2*q*q-.5)*db-2*q)/b
            dx,dy,dxy = dx+w*px,dy+w*qy,dxy+w*px*qy
        return np.stack((k,k*dy,k*dx,k*dxy), axis=-1)
    ratio = 2.5 if model=='mix25' else 2.
    answer = np.zeros((*r.shape,4))
    for i,a,da in weights(x,ratio):
        for j,b,db in weights(y,ratio):
            inv = ratio**(-2*i)
            k = (i==j)*np.exp(-.5*r*r*inv)
            c = r*inv
            answer += np.stack((k*a*b,k*a*(db-b*c),k*b*(da+a*c),
                                k*((da+a*c)*(db-b*c)+a*b*inv)),axis=-1)
    return answer


def save_csv(path, rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ks(x, cdf=ndtr):
    v = cdf(np.sort(x))
    p = np.arange(1,len(x)+1)/len(x)
    return float(max((p-v).max(),(v-p+1/len(x)).max()))


def diagnostics(d, cov):
    """Known zero means. Compare draws to their own finite covariance."""
    a,b = d[:,0,0], d[:,1,0]
    var0, var1, c = cov[0,0],cov[1,4],cov[1,0]
    u = a/math.sqrt(var0)
    v = (b-c/var0*a)/math.sqrt(var1-c*c/var0)
    q = d[:,0,1]/math.sqrt(cov[0,3])
    slope = d[:,1,1]/math.sqrt(cov[1,5])
    z = np.stack((u,v,q,slope))
    center = z-z.mean(axis=1,keepdims=True)
    w = center/z.std(axis=1,keepdims=True)
    # Check G,G' at the probe against all four neighbors including itself.
    products = d[:,0,:,None,None]*d[:,None,:,:]
    sample = products.mean(axis=0).transpose(1,0,2).reshape(len(LAGS),4)
    se = products.std(axis=0,ddof=1).transpose(1,0,2).reshape(len(LAGS),4)/math.sqrt(len(d))
    err = np.abs(sample-cov[:,:4])
    return dict(ks_value=ks(u),ks_slope=ks(q),ks_whitened=ks(v),
                ks_radial=ks(u*u+v*v,lambda r: -np.expm1(-r/2)),
                max_abs_skew=float(abs((w**3).mean(1)).max()),
                max_abs_excess=float(abs((w**4).mean(1)-3).max()),
                max_cov_z=float(np.max(err/np.maximum(se,1e-14))))


def collect(out,draws):
    raw = np.genfromtxt(out/'gram.csv',delimiter=',',skip_header=1,usecols=range(1,11))
    a = raw.reshape(4,4,2,258,len(LAGS),10)
    if not np.all(np.isfinite(a)):
        raise ValueError('Bad CPU Gram')
    d = np.fromfile(out/'draws.bin',dtype='=f8').reshape(4,4,draws,len(LAGS),2)
    if not np.all(np.isfinite(d)):
        raise ValueError('Nonfinite CPU samples')
    np.testing.assert_allclose(a[0,:,0,0,0,0],H)
    np.testing.assert_allclose(a[0,0,0,0,:,3],LAGS)
    np.testing.assert_allclose(a[0,0,0,0,0,2],P)
    rows, gauss, labels = [], [], []
    for i,name in enumerate(MODELS):
        x = a[i,0,0,:,:,2]
        y = x+LAGS
        truth = target(name,x,y)
        x0, y0 = target(name,x,x),target(name,y,y)
        # Test continuous jet formulas independently of C++ coefficient rows.
        np.testing.assert_allclose(x0[:,:,0],1.,atol=1e-12)
        np.testing.assert_allclose(x0[:,:,1:3],0.,atol=1e-12)
        np.testing.assert_allclose(target(name,y,x)[:,:,[0,2,1,3]],truth,atol=1e-12)
        eps = 1.e-5
        grad = (target(name,x+eps,y)-target(name,x-eps,y))/(2*eps)
        np.testing.assert_allclose(grad[:,:,:2],truth[:,:,2:],atol=2.e-8)
        denom = np.sqrt(np.stack((x0[:,:,0]*y0[:,:,0],x0[:,:,0]*y0[:,:,3],
                                  x0[:,:,3]*y0[:,:,0],x0[:,:,3]*y0[:,:,3]),axis=-1))
        group = []
        for j,h in enumerate(H):
            for wide in range(2):
                g = a[i,j,wide,:,:,4:8]
                # Group 0 is the selected figure pair and never enters the sweep.
                e = (g[1:]-truth[1:])/denom[1:]
                rms = np.sqrt(np.mean(e**2,axis=(0,1)))
                row = dict(model=name,h=h,radius_ell=5. if wide else (3. if i<2 else 3/math.sqrt(2)),
                           k_rmse=rms[0],ks_rmse=rms[1],kt_rmse=rms[2],kts_rmse=rms[3],
                           k_max=np.max(abs(e[:,:,0])),kts_max=np.max(abs(e[:,:,3])),
                           var_max=np.max(abs(e[:,0,0])),dvar_max=np.max(abs(e[:,0,3])),
                           neighbor_rmse=np.sqrt(np.mean(e[:,1,0]**2)))
                rows.append(row)
                if wide:
                    continue
                # The neighbor's variance is needed for the joint confidence ellipse.
                gy = a[i,j,wide,0,:,4:].copy()
                gauss.append(dict(model=name,h=h,draws=draws,**diagnostics(d[i,j],gy)))
                group.append(gy)
        labels.append(group)
    if max(z['max_cov_z'] for z in gauss)>7:
        raise RuntimeError('CPU sample covariance disagrees with the Hermite Gram')
    return d,np.array(labels),rows,gauss

def density(xy,color,bound):
    """Dense joint samples as a raster histogram, axes and contours are vector."""
    size=192
    bins=np.histogram2d(*xy,bins=size,range=[(-bound,bound)]*2)[0].T[::-1]
    # Square-root tone mapping for tails. Do not smooth across thin ellipses.
    alpha=np.sqrt(bins/max(bins.max(),1))[:,:,None]
    rgb=(255-alpha*(255-np.asarray(color))).astype('uint8')
    def block(name,data):
        return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data))
    hdr=struct.pack('>2I5B',size,size,8,2,0,0,0)
    raw=b''.join(b'\x00'+line.tobytes() for line in rgb)
    png=(b'\x89PNG\r\n\x1a\n'+block(b'IHDR',hdr)
         +block(b'IDAT',zlib.compress(raw,8))+block(b'IEND',b''))
    return base64.b64encode(png).decode('ascii')


def sparse_covariance(radius):
    """E[jet(t) jet(t+r)^T] with a hard cutoff, sigma=ell=1.
    Integrate the kernel and its interior slope over the common support.
    Taking derivatives of the truncated covariance would add boundary terms
    that the production gradient sampler does not use.
    """
    a=np.maximum(radius-LAGS/math.sqrt(2.),0.)
    e=erf(a)
    c=np.exp(-.5*LAGS**2)
    h=2*a*np.exp(-a*a)/math.sqrt(math.pi)
    block=np.column_stack((e,-LAGS*e,LAGS*e,(1-LAGS**2)*e-h))*c[:,None]
    # Independent quadrature in local coordinates, signs averaged out.
    nodes,weights=np.polynomial.legendre.leggauss(48)
    for i,r in enumerate(LAGS):
        center=r/math.sqrt(2.)
        z=nodes*a[i]
        def jet(q):
            return np.vstack((np.ones_like(q),q*math.sqrt(2.)))*np.exp(-.5*q*q)
        gram=(jet(z+center)*weights)@jet(z-center).T*a[i]/math.sqrt(math.pi)
        np.testing.assert_allclose(gram.ravel(),block[i],atol=1e-12)
    return np.column_stack((block,np.tile(block[0,[0,3]],(len(LAGS),1))))


def sparse_excess(radius):
    """Excess kurtosis of the value for one signed uniform impulse per cell."""
    phase=(math.sqrt(2.)*P)%radius
    lo=np.maximum(-radius,radius*np.arange(-1,2)-phase)
    hi=np.minimum(radius,radius*np.arange(0,3)-phase)
    def moment(p):
        q=math.sqrt(p/2)
        return math.sqrt(math.pi)*(erf(q*hi)-erf(q*lo))/(2*radius*q)
    m2=moment(2)
    return np.sum(moment(4)-3*m2*m2)/np.sum(m2)**2


def covariance_pairs(m,lag):
    return np.array([[[m[0,0],m[lag,0]],[m[lag,0],m[lag,4]]],
                     [[m[0,0],m[0,1]],[m[0,1],m[0,3]]],
                     [[m[0,3],m[lag,3]],[m[lag,3],m[lag,5]]]])


def ellipse_stats(pair,cov):
    z=np.linalg.solve(np.linalg.cholesky(cov),np.asarray(pair))
    r2=(z*z).sum(axis=0)
    return float(np.mean(r2<=-2*math.log(.05))),ks(r2,lambda r:-np.expm1(-r/2))


def sparse_comparison(out,d,c):
    with (out/'sparse_se_config.csv').open(encoding='utf8') as f:
        config=list(csv.DictReader(f))
    counts=[int(m['impulses']) for m in config]
    draws=d.shape[2]
    if counts!=[1,3,10,30] or any(int(m['draws'])!=draws for m in config):
        raise ValueError('Incompatible sparse SE data. Regenerate with --sparse.')
    radius=float(config[0]['radius_local'])
    for m,n in zip(config,counts):
        np.testing.assert_allclose([float(m[k]) for k in ('radius_local','scale','normalization_sq')],
                                   [radius,math.sqrt(2.),n*math.sqrt(math.pi)/radius],rtol=1.e-6)
    raw=np.fromfile(out/'sparse_se.bin',dtype='=f8').reshape(len(counts),draws,len(LAGS),2)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite sparse SE samples')
    fixed=H.index(.5)
    samples=np.concatenate((d[0,fixed:fixed+1],raw))
    covs=np.stack([c[0,fixed]]+[sparse_covariance(radius)]*len(counts))
    titles=['Lattice h = 0.5']+[f'Sparse N = {n}' for n in counts]
    metrics=[]
    unit_excess=sparse_excess(radius)
    for name,data,model,n in zip(titles,samples,covs,[None]+counts):
        diag=diagnostics(data,model)
        if diag['max_cov_z']>7:
            raise RuntimeError(f'{name} samples deviate from expected covariance: {diag}')
        f,u=data[:,0,:].T
        centered=f-f.mean()
        kurtosis=np.mean(centered**4)/np.mean(centered**2)**2-3
        for i,r in enumerate(LAGS):
            y,v=data[:,i,:].T
            row=dict(method=name,lag=r,draws=draws,kurtosis=kurtosis,
                     expected_kurtosis=unit_excess/n if n else 0.,
                     ks_value=diag['ks_value'],ks_slope=diag['ks_slope'],
                     max_cov_z=diag['max_cov_z'])
            for j,(key,a,b) in enumerate((('gg',f,y),('gd',f,v),('dg',u,y),('dd',u,v))):
                row[key+'_expected']=model[i,j]
                row[key+'_measured']=np.mean(a*b)
            for key,pair,cov in zip(('gg','same_gd','dd'),((f,y),(f,u),(u,v)),covariance_pairs(model,i)):
                # At zero separation a repeated variable gives a singular 2D law.
                stats=ellipse_stats(pair,cov) if i or key=='same_gd' else (None,None)
                row[key+'_inside'],row[key+'_radial_ks']=stats
            metrics.append(row)
    save_csv(out/'sparse_se.csv',metrics)
    return samples,covs,titles,metrics,radius


def sparse_panel(out,comparison):
    samples,covs,titles,metrics,radius=comparison
    pages=[f'''<section id="sparse-se"><h2>平稳 SE　·　固定格点与稀疏卷积</h2>
    <p>左列为 Lattice，Δ = 0.5ℓ。右侧四列直接调用 Tungsten 的 Sparse Conv 1D（UNI）。每格分别放入 1、3、10、30 个随机脉冲，<b>N = 10</b> 对应此前的场景实验。各列均为 {samples.shape[1]:,} 次实现，σ = ℓ = 1，t = 0.84，s = t + d。</p>
    <p class="small">黑色虚线表示连续 SE，红色实线表示与各方法理论协方差匹配的高斯分布。两种协方差很接近，曲线常常重合。蓝色来自实际样本。请观察 N = 1 的同点场值与导数，再比较 N = 10。图中百分数为全部样本落入红色椭圆的比例。</p>
    <label>点间距 d / ℓ　<select id="sparse-lag" onchange="document.querySelectorAll('.sparse-plot').forEach(p=>p.hidden=p.id!=='sparse'+this.value)">''']
    for i in [2,1,3,4]:
        pages.append(f'<option value="{i}">{LAGS[i]:g}</option>')
    pages.append('</select></label>')
    for i in [2,1,3,4]:
        path=out/f'sparse_se_{LAGS[i]:g}.svg'
        svg=figure(0,samples,covs,i,titles)
        path.write_text(svg,encoding='utf8')
        hide='' if i==2 else 'hidden'
        pages.append(f'<div class="sparse-plot scroll" id="sparse{i}" {hide}>{svg}<a href="{path.name}">独立 SVG 图</a>　<a href="sparse_se.csv">统计数据 CSV</a>')
        pages.append('<table><tr><th>方法</th><th>邻点场值<br>理论协方差</th><th>邻点场值<br>实测二阶矩</th><th>超额峰度<br>理论 / 实测</th><th>邻点场值<br>椭圆覆盖率</th><th>邻点场值<br>半径 KS</th><th>邻点导数<br>半径 KS</th></tr>')
        for m in metrics:
            if m['lag']!=LAGS[i]:
                continue
            pages.append(f"""<tr><td>{m['method']}</td><td>{m['gg_expected']:.6f}</td><td>{m['gg_measured']:.6f}</td>
                <td>{m['expected_kurtosis']:+.3f} / {m['kurtosis']:+.3f}</td><td>{m['gg_inside']:.2%}</td>
                <td>{m['gg_radial_ks']:.4f}</td><td>{m['dd_radial_ks']:.4f}</td></tr>""")
        pages.append('</table></div>')
    pages.append(f'''<p>稀疏卷积在每格内均匀抽取 N 个位置，权重为 ±1。归一化后，理论二阶矩与 N 无关。当前观测点上，场值的理论超额峰度约为 {metrics[len(LAGS)]['expected_kurtosis']:.3f} / N，随 N 增大趋向高斯分布的 0。红线使用高斯的 95% 阈值，稀疏卷积样本的覆盖率需实测。即使覆盖率接近 95%，分布形状也可以不同。半径 KS 检查按各自理论协方差白化后，平方半径与 χ²(2) 的分布差异。</p>
    <details><summary>支撑截断和统计口径</summary>
    <p>局部卷积坐标的格宽与支撑半径 R = {radius:g}，即世界距离 Rℓ/√2。N 是每格脉冲数，h 是 Lattice 格距比例。两者使用各自的参数，未对齐计算预算。不同 N 共享种子，每一列内对同一实现的所有位置共用同一组脉冲。</p>
    <p class="formula">r = (s−t)/ℓ，a = max(0, R−|r|/√2)，c = exp(−r²/2)，E = erf(a)<br>
    Cov[G(t), G(s)] = c E<br>Cov[G′(t), G′(s)] = c [(1−r²) E − 2a exp(−a²)/√π]，σ = ℓ = 1</p>
    <p>上式对随机位置与符号取期望。与 CPU 一致，梯度只取硬截断范围内高斯脉冲的导数。表格使用零均值下的样本二阶矩。每个二维直方图按自身最高计数做平方根映射。所有数值统计包含图框外的样本。<a href="sparse_se_config.csv">采样配置</a>　<a href="sparse_se.bin">稀疏卷积原始样本</a></p>
    </details></section>''')
    return ''.join(pages)


def figure(idx,d,c,lag,titles=None):
    x=P+LAGS
    name=MODELS[idx]
    ref=np.column_stack((target(name,np.full_like(x,P),x),target(name,x,x)[:,[0,3]]))
    truth=covariance_pairs(ref,lag)
    compare=titles is not None
    if not compare:
        titles=[f'h = {h:g}' for h in H]
    pdf_scale=119 if compare else 165
    scale=np.sqrt(np.diagonal(truth,axis1=1,axis2=2))
    den=scale[:,:,None]*scale[:,None,:]
    truth=truth/den
    width_px=96+244*len(titles)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_px}" height="942" viewBox="0 0 {width_px} 942">',
         '<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif" fill="#162f4a" font-size="14">']
    put=svg.append
    side=214
    bound=3.5
    def px(z):
        return (1+z/bound)*(side/2)
    def line(x,y,col,dash='',thick=1.6):
        pts=' '.join(f'{a:.2f},{b:.2f}' for a,b in zip(x,y))
        put(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{thick}" {dash}/>')
    def label(x,y,s,size=14,anchor="middle"):
        put(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{s}</text>')
    label(20,24,f'{NAMES[idx]}    /    t = {P:g}, s = t + {LAGS[lag]:g}    /    {len(d[0]):,} samples',17,'start')
    dash='stroke-dasharray="5 4"'
    model_label='Gaussian with model covariance' if compare else 'CPU Gram'
    for start,caption,color,style in ((621,'Continuum','#102534',dash),(786,model_label,'#dd5735','')):
        line([start,start+32],[19,19],color,style,2)
        label(start+40,24,caption,14,'start')
    put(f'<rect x="{width_px-138}" y="10" width="20" height="13" fill="#316eb7"/>')
    label(width_px-110,24,'Draws',14,'start')
    label(88,127,'PDF',14,'end')
    for row,axis in enumerate(['G(s)','G′(t)','G′(s)']):
        v=198+row*244
        label(57,v+111,axis,16,'end')
        for n in [-3,0,3]:
            label(87,v+px(-n)+4,n,12,'end')
    ang=np.linspace(0.,2*math.pi,130)
    circle=math.sqrt(-2*math.log(.05))*np.array([np.cos(ang),np.sin(ang)])
    for col,title in enumerate(titles):
        start=99+244*col
        label(start+side/2,58,title,18)
        gram=covariance_pairs(c[col],lag)/den
        f,u=d[col,:,0,:].T
        y,v=d[col,:,lag,:].T
        bins=np.linspace(-bound,bound,65)
        hist=np.histogram(f,bins)[0]/len(f)/(bins[1]-bins[0])
        put(f'<g transform="translate({start},73)"><rect width="{side}" height="91" fill="#f4f7fa"/>')
        for r,l in enumerate(hist):
            put(f'<rect x="{px(bins[r]):.2f}" y="{91-pdf_scale*l:.2f}" width="{side/64:.2f}" height="{pdf_scale*l:.2f}" fill="#8cb4e2"/>')
        q=np.linspace(-bound,bound,100)
        for var,color,style in ((gram[0,0,0],'#dd5735',''),(1.,'#102534',dash)):
            line(px(q),91-pdf_scale*np.exp(-.5*q*q/var)/math.sqrt(2*math.pi*var),color,style)
        put('</g>')
        for k,pair in enumerate(((f,y),(f,u),(u,v))):
            photo=density(np.array(pair)/scale[k,:,None],[20,74,173],bound)
            put(f'<g transform="translate({start},{198+k*244})">')
            put(f'<image width="{side}" height="{side}" href="data:image/png;base64,{photo}"/>')
            for n in [-3,0,3]:
                line([px(n)]*2,[0,side],'#bed1df','stroke-opacity="0.52"',.8)
                line([0,side],[px(n)]*2,'#bed1df','stroke-opacity="0.52"',.8)
                label(px(n),side+16,n,12)
            for m,color,style in ((gram[k],'#dd5735',''),(truth[k],'#102534',dash)):
                vals,vec=np.linalg.eigh(m)
                a,b=vec@(np.sqrt(np.maximum(vals,0))[:,None]*circle)
                line(px(a),px(-b),color,style,1.7)
            if compare:
                inside,_=ellipse_stats(np.array(pair)/scale[k,:,None],gram[k])
                put('<rect x="1" y="1" width="57" height="19" fill="white" opacity=".92"/>')
                label(6,15,f'{inside:.2%}',12,'start')
            put(f'<rect width="{side}" height="{side}" fill="none" stroke="#afc2d2"/>')
            label(side/2+42,side+17,'G′(t)' if k==2 else 'G(t)',14)
            put('</g>')
    foot=('Empirical coverage inside the red Gaussian 95% ellipse · axes in SE standard deviations · fixed probe'
          if compare else '95% ellipses · axes in continuum standard deviations · marginal PDF at t · fixed phase')
    label(width_px/2,936,foot,13)
    put('</g></svg>')
    return ''.join(svg)

def report(out,d,c,rows,gauss,comparison=None):
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>固定相位的沿线协方差 | GPIS A</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f8;color:#132a43;margin:0 auto;padding:36px 16px 60px;max-width:1170px;font:16px/1.7 "Segoe UI","Microsoft YaHei",sans-serif}
h1{font-size:clamp(26px,4vw,40px);line-height:1.3;margin:12px 0}
h2{font-size:21px;margin:0 0 10px}h3{font-size:18px;margin:12px 0 4px}
section{margin:18px 0 0;padding:22px 26px;border:1px solid #dce6ed;border-radius:15px;background:white}
p{margin:8px 0;color:#40576e}b,a{color:#005a83}a{text-underline-offset:3px}
select{padding:6px 14px;border-radius:6px;background:#f4f8fc;color:#083751;border:1px solid #b8cbd9;font:inherit;margin:0 12px 8px 0}
svg{width:100%;height:auto;display:block}table{border-collapse:collapse;min-width:540px;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #d9e4ee;padding:6px}td:first-child,th:first-child{text-align:left}
td.active,th.active{background:#e5f4fa;color:#024e70}th{color:#4a6478;font-weight:500}
.scroll{overflow-x:auto}.small{font-size:14px}.formula{padding:12px;background:#f2f6f9;border-left:3px solid #1290b0;font-family:Georgia,serif;color:#0a4262}
@media(max-width:700px){section{padding:16px 10px}svg{min-width:700px}}
</style><body><b>GPIS　/　实验 A　·　CPU 采样</b>
<h1>沿线场值和导数的联合分布</h1>
<p>固定观测位置、零均值、单位振幅。每个模型都与自己的未截断连续核比较。这里的导数是沿射线的导数，未涉及横向梯度或命中法线。</p>''']
    emit=page.append
    if comparison is not None:
        emit('<a href="#sparse-se">平稳 SE 与稀疏卷积</a>　<a href="#lattice">四种 Lattice 核的格距收敛</a>')
        emit(sparse_panel(out,comparison))
    kmax=max(r['k_rmse'] for r in rows if r['h']==.5 and r['radius_ell']<5)
    dmax=max(r['kts_rmse'] for r in rows if r['h']==.5 and r['radius_ell']<5)
    emit(f'''<section id="lattice"><h2>从粗格距到细格距</h2>
    <p>在这组受控参数下，默认半径和 <b>h = 0.5</b> 时，四个模型的场值协方差归一化 RMSE 均不超过 <b>{kmax:.4%}</b>，导数协方差均不超过 <b>{dmax:.4%}</b>。这些是扫描点上的均方根误差，不能解释为任意位置的最大误差。</p>
    <label>模型 <select onchange="switchPlot()" id="model">{''.join(f'<option value="{m}">{n}</option>' for m,n in zip(MODELS,LABELS))}</select></label>
    <label>间隔 <select onchange="switchPlot()" id="lag"><option value="1">0.1</option><option value="2">0.5</option></select></label>''')
    for idx,model in enumerate(MODELS):
        for lag in [1,2]:
            svg=figure(idx,d[idx],c[idx],lag)
            path=out/f'joint_{model}_{LAGS[lag]:g}.svg'
            path.write_text(svg,encoding='utf-8')
            hide='' if idx==0 and lag==1 else 'hidden'
            emit(f'<div class="scroll plot" {hide} id="{model}{lag}">{svg}<a href="{path.name}">独立 SVG 图</a></div>')
    emit('''<script>function switchPlot(){let name=document.getElementById("model").value+document.getElementById("lag").value;document.querySelectorAll(".plot").forEach(el=>el.hidden=el.id!==name)}</script>
    <p class="small">首行是 G(t) 的密度。以下三行分别比较邻点场值、同点场值与导数、邻点导数。蓝色为 CPU 实际采样的二维直方图，亮度按计数的平方根映射，每格子图单独缩放。橙色实线和黑色虚线分别给出离散 Gram 与连续核的 95% 高斯概率椭圆。两轴均使用连续目标的标准差归一化，图中 t = 0.84。</p></section>
    <section><h2>离散误差与截断效应</h2>
    <p>在 0 到 8 之间取 257 个等距区间中点 t，令 s = t + r，r ∈ {0, 0.1, 0.5, 1, 2}，共 1,285 对。每对先用连续目标两变量标准差之积归一化协方差之差，再求均方根。表内是无量纲小数。</p>''')
    def table(head,body):
        def fields(row,tag):
            return '<tr>'+''.join(f'<{tag} class="{cl}">{item}</{tag}>' for item,cl in row)+'</tr>'
        emit('<div class="scroll"><table>'+fields(head,'th')+''.join(fields(row,'td') for row in body)+'</table></div>')
    for attr,title in [('k_rmse','场值协方差'),('kts_rmse','沿射线导数协方差')]:
        emit('<h3>'+title+' · RMSE</h3>')
        head=[('模型','')]+[(f'h = {h:g}','active' if h==.5 else '') for h in H]+[('h = 0.25，半径 5ℓ','')]
        body=[]
        for code,label in zip(MODELS,LABELS):
            vals=[r for r in rows if r['model']==code and (r['radius_ell']<5 or r['h']==.25)]
            body.append([(label,'')]+[(f"{r[attr]:.4g}",'active' if r['h']==.5 else '') for r in vals])
        table(head,body)
    emit('''<p>固定截断时，细化格距不保证误差单调下降。以双层 2.5 倍为例，从 h = 0.5 减到 0.25 后，默认半径的场值误差反而增大。扩大支撑半径后误差明显下降。格距会改变端点截断位置和过渡宽度，核导数对边缘形状尤其敏感。</p>
    <p class="small">单层默认支撑半径为 3ℓ，变宽核在外侧 0.5ℓ 内平滑衰减。双层默认各为 3ℓᵢ/√2。平稳及双层的离散端点受整格取整影响。所有格距和 5ℓ 对照均已写入 CSV。</p></section>''')
    emit(f'''<section><h2>高斯性与实际采样复核</h2>
    <p>令 z 为独立标准正态系数。将实际 Hermite 多项式对这些系数的权重及其导数排成矩阵 W。固定格点相位、参数和取样位置后，所有场值和导数都来自线性变换。</p>
    <p class="formula">X = Wz　⇒　X ∼ N(0, WWᵀ)</p>
    <p>粗格距也可产生高斯分布。细化所改变的是协方差。上表直接使用权重 Gram，不含采样误差。另在 t = 0.84，s = 0.94，按每组 {len(d[0,0]):,} 个种子调用实际 CPU 多项式求值，检查分布是否与同格距下的离散预测一致。</p>
    <p>对邻点场值按离散 Gram 白化，检查平方半径与 χ²(2) 的 KS 距离。16 组中该距离最大为 {max(r["ks_radial"] for r in gauss):.5f}。对每组五个间隔的场值与导数组合共 20 个交叉二阶矩，最大偏差为 {max(r["max_cov_z"] for r in gauss):.2f} 个样本标准误。这里给出描述性统计，不用于证明随机数的独立性或高斯性。</p></section>''')
    emit('''<section><h2>四种连续极限的定义</h2>
    <p>平稳 SE 取 ℓ = 1。其余模型采用同一长度曲线 ℓ(t) = 2·2<sup>min(t,8)/8</sup> − 1，t ≥ 0。单层的步长 Δ = hℓ<sub>min</sub>，双层每个尺度的步长 Δᵢ = hℓᵢ。</p>
    <p class="formula">SE　 K(t,s) = exp[−(s−t)²/2]<br>SVLS　 K(t,s) = √(2ab/(a²+b²)) exp[−(s−t)²/(a²+b²)]，a = ℓ(t)，b = ℓ(s)<br>Two levels　 K(t,s) = ∑ᵢ wᵢ(t)wᵢ(s) exp[−(s−t)²/(2ℓᵢ²)]</p>
    <p>双层的尺度 ℓᵢ = qⁱ，q 取 2.5 或 2。各层噪声独立。每点选相邻两层包围局部相关长度，按长度线性插值后将两权重归一到单位二范数。其余层权重为零。导数协方差为 ∂<sub>t</sub>∂<sub>s</sub>K，包含变宽与混合权重的导数。双层核与 SVLS 的连续目标本身可以不同。本实验未将其差异计入离散误差。</p>
    <p><a href="convergence.csv">误差表 CSV</a>　<a href="gaussianity.csv">采样复核 CSV</a>　<a href="gram.csv">离散 Gram CSV</a>　<a href="metrics.json">指标 JSON</a>　<a href="draws.bin">原始样本</a></p>
    <p class="small">原始样本为本机端序 float64，按模型、格距、种子、间隔、场值及导数的顺序排列。模型与格距按表头，间隔按上文升序，最后一维连续。仅默认半径导出样本。通过 tools/surface_compare/lattice_convergence.py 复现。</p></section></body></html>''')
    (out/'index.html').write_text(''.join(page),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/gpis-validation/convergence')
    parser.add_argument('--exe',type=Path,default=ROOT/'build'/('Release/lattice_convergence.exe' if os.name=='nt' else 'lattice_convergence'))
    parser.add_argument('--draws',type=int,default=32768)
    parser.add_argument('--reuse',action='store_true',help='replot existing samples')
    parser.add_argument('--sparse',action='store_true',help='include the stationary SE sparse 1D experiment')
    parser.add_argument('--sparse-exe',type=Path,default=ROOT/'build'/('Release/sparse_se_convergence.exe' if os.name=='nt' else 'sparse_se_convergence'))
    args=parser.parse_args()
    if not args.reuse:
        subprocess.run([args.exe,args.out,str(args.draws)],check=True)
        if args.sparse:
            subprocess.run([args.sparse_exe,args.out,str(args.draws)],check=True)
    d,c,rows,gauss=collect(args.out,args.draws)
    comparison=sparse_comparison(args.out,d,c) if args.sparse else None
    save_csv(args.out/'convergence.csv',rows)
    save_csv(args.out/'gaussianity.csv',gauss)
    data=dict(probe=P,lags=LAGS.tolist(),draws=args.draws,errors=rows,gaussian=gauss)
    if comparison is not None:
        data['sparse_se']=comparison[3]
    (args.out/'metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    report(args.out,d,c,rows,gauss,comparison)
    print(args.out/'index.html')


if __name__=='__main__':
    main()
