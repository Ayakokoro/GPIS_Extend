"""Read tilted_plane_probe outputs. Requires NumPy and the Python standard library."""
import argparse
import base64
import csv
import math
import struct
import zlib

import numpy as np
from tilted_plane import OUT, ELL, SIGMA, MODES, load, save

NAMES = ['depth', 'depth2', 'nx', 'ny', 'nz', 'diffuse', 'gloss', 'normal_loss']
LABELS = {'fixed':'固定相位 · 0.5ℓ','random':'随机相位 · 0.5ℓ','sparse':'稀疏卷积 · 1D',
          'coarse':'固定相位 · 2ℓ','coarse-random':'随机相位 · 2ℓ'}


def gray_png(path, data):
    """Lossless display of a scalar buffer in linear [0,1] units."""
    u = np.clip(data*255+.5,0,255).astype('uint8')
    h,w = u.shape
    def packet(key,d):
        return struct.pack('>I',len(d))+key+d+struct.pack('>I',zlib.crc32(key+d))
    b = b'\x89PNG\r\n\x1a\n'+packet(b'IHDR',struct.pack('>IIBBBBB',w,h,8,0,0,0,0))
    b += packet(b'IDAT',zlib.compress(b''.join(b'\0'+r.tobytes() for r in u)))+packet(b'IEND',b'')
    path.write_bytes(b)
    return 'data:image/png;base64,'+base64.b64encode(b).decode()


def measure(x, cycles):
    """The harmonic is specified before observing the images. Each y row has
    independent noise and a complete, identical sweep, so estimate uncertainty
    from the spread between row coefficients, not between image pixels."""
    h,w,_ = x.shape
    theta = 2*np.pi*cycles*(np.arange(w)+.5)/w
    rows = 2*np.einsum('hwc,w->hc',x,np.exp(-1j*theta))/w
    avg = x.mean((0,1))
    a = rows.mean(axis=0)
    se = rows.std(axis=0,ddof=1)/np.sqrt(h)
    return {k:dict(mean=float(v),amplitude=float(abs(c)),cosine=float(c.real),
                   sine=float(-c.imag),complex_se=float(s),snr=float(abs(c)/max(s,1.e-16)))
            for k,v,c,s in zip(NAMES,avg,a,se)}


def percent(d):
    return 100*d['amplitude']/abs(d['mean'])


def read_all(root):
    stats, images, inputs, counts = {}, {}, {}, {}
    for name,(spacing,_) in MODES.items():
        spec = load(root/(name+'.json'))
        inputs[name] = {k:spec[k] for k in ['width','height','spp','seed']}
        h,w = spec['height'],spec['width']
        if h<2 or w%16:
            raise ValueError('Need at least two rows and a multiple of 16 columns')
        counts[name] = load(root/f'{name}-counts.json')
        if counts[name]['hits'] != h*w*spec['spp']:
            raise ValueError('Incomplete probe')
        data = np.fromfile(root/(name+'.bin'),'<f8').reshape(h,w,len(NAMES))
        if not np.isfinite(data).all() or np.any(data[:,:,1] < data[:,:,0]**2-1e-10):
            raise ValueError('Invalid first-hit moments')
        cycles = round(.5/(ELL*(spacing or .5)))
        if w<cycles*4:
            raise ValueError('Need at least four samples per lattice period')
        stats[name] = dict(cycles=cycles, **measure(data,cycles))
        images[name] = data
        print(name, {key:(round(percent(stats[name][key]),5),round(stats[name][key]['snr'],2))
                     for key in ['depth2','normal_loss','diffuse','gloss']})
    if any(s!=inputs['fixed'] for s in inputs.values()):
        raise ValueError('Mismatched runs')
    confirmation = {}
    if root.name == 'main' and (root.parent/'confirm'/'random-counts.json').is_file():
        folder = root.parent/'confirm'
        runs = [load(folder/f'{label}.json') for label in ['fixed','random']]
        c = runs[0]
        assert c['width']==w and c['height']==h and not c['random_phase'] and runs[1]==dict(c,random_phase=True)
        pair = [np.fromfile(folder/f'{label}.bin','<f8').reshape(h,w,len(NAMES))
                for label in ['fixed','random']]
        diff = measure(pair[0]-pair[1],16)
        confirmation = dict(seed=c['seed'],spp=c['spp'],paired=diff,
                            fixed=measure(pair[0],16),random=measure(pair[1],16))
    save(root/'metrics.json',dict(settings=inputs['fixed'],methods=stats,counts=counts,
                                  confirmation=confirmation))
    with (root/'columns.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['mode','x','phase',*NAMES])
        for name,data in images.items():
            for x,row in enumerate(data.mean(0)):
                writer.writerow([name,x,((x+.5)*stats[name]['cycles']/w)%1,*row])
    return inputs['fixed'],stats,images,counts['sparse'],confirmation


def chart(images,stats,names,channel):
    """Average the repeated periods within the same phase bin."""
    key = NAMES[channel]
    colors = ['#04736b','#da602c','#61789c']
    coords = []
    for name,c in zip(names,colors):
        data = images[name]
        k = stats[name]['cycles']
        xs = data[:,:,channel].mean(0).reshape(k,-1).mean(0)
        t = (np.arange(len(xs))+.5)/len(xs)
        mid = stats[name][key]['mean']
        rel = (xs/mid-1)*100
        coords.append((t,rel,c))
    scale = max(max(abs(x)) for t,x,c in coords)*1.12+1e-7
    s = '<svg viewBox="0 0 460 202" role="img" aria-label="各相位相对均值的变化">'
    for y,v in [(21,scale),(94,0),(167,-scale)]:
        s+=f'<path d="M62 {y}H450" stroke="#dae0e1"/><text x="54" y="{y+4}" text-anchor="end">{v:.2f}%</text>'
    for a in [0,.25,.5,.75,1]:
        s+=f'<text x="{62+388*a}" y="187" text-anchor="middle">{a:g}</text>'
    for t,ys,c in reversed(coords):
        curve = ' '.join(f'{62+388*a:.2f},{94-73*v/scale:.2f}' for a,v in zip(t,ys))
        s+=f'<polyline points="{curve}" fill="none" stroke="{c}" stroke-width="1.6"/>'
    return s+'</svg>'


def paired_plot(root,confirm):
    # Match coefficient and transverse draws, then average the 16 periods.
    c=load(root.parent/'confirm'/'fixed.json')
    w,h=c['width'],c['height']
    def response(name):
        return np.fromfile(root.parent/'confirm'/f'{name}.bin','<f8').reshape(h,w,8)[:,:,5]
    d=(response('fixed')-response('random')).reshape(h,16,-1).mean(1)
    d*=100/confirm['fixed']['diffuse']['mean']
    avg=d.mean(0)
    err=d.std(0,ddof=1)/np.sqrt(h)
    avg-=avg.mean()
    t=(np.arange(len(avg))+.5)/len(avg)
    yscale=max(np.abs(avg)+2*err)*1.14
    def pts(x,y):
        return ' '.join(f'{100+750*u:.2f},{111-91*v/yscale:.2f}' for u,v in zip(x,y))
    r='<svg viewBox="0 0 880 240" role="img" aria-label="默认格距下的漫反射配对差值">'
    for y,v in [(20,yscale),(111,0),(202,-yscale)]:
        r+=f'<path d="M100 {y}H850" stroke="#d3dedf"/><text x="92" y="{y+4}" text-anchor="end">{v:.4f}%</text>'
    for a in [0,.25,.5,.75,1]:
        r+=f'<text x="{100+750*a}" y="224" text-anchor="middle">{a:g}</text>'
    r+=f'<polygon points="{pts(t,avg+2*err)} {pts(t[::-1],(avg-2*err)[::-1])}" fill="#cde9e5"/>'
    r+=f'<polyline points="{pts(t,avg)}" stroke="#04736b" fill="none" stroke-width="1.6"/>'
    a=2*np.pi*t
    fit=2*(np.cos(a)*(avg*np.cos(a)).mean()+np.sin(a)*(avg*np.sin(a)).mean())
    r+=f'<polyline points="{pts(t,fit)}" stroke="#bc491b" stroke-dasharray="6 4" fill="none" stroke-width="2.5"/>'
    return r+'</svg>'


def report(root):
    cfg,stats,images,sparse,confirm = read_all(root)
    note = ''
    if confirm:
        msg = []
        for label,key in [('漫反射','diffuse'),('高光响应','gloss'),('深度残差二阶矩','depth2'),('法线偏离量','normal_loss')]:
            x = confirm['paired'][key]
            scale = 100/confirm['fixed'][key]['mean']
            msg.append(f'<tr><th>{label}</th><td>{x["amplitude"]*scale:.5f}%</td>'
                       f'<td>{x["complex_se"]*scale:.5f}%</td><td>{x["snr"]:.1f}</td></tr>')
        note = f"""<h2>0.5ℓ 的配对验证</h2>
<p>种子 {confirm['seed']}，每组 {confirm['spp']} spp。固定和随机相位共用几何系数及横向梯度随机数。
逐像素相减后测量 16 周期的第一谐波，再除以固定相位组的均值。该差值有助于检测微弱但可重复的偏差。</p>
<div style="overflow:auto"><table><tr><th>观测量</th><th>配对振幅</th><th>复系数标准误</th><th>振幅 / 标准误</th></tr>{''.join(msg)}</table></div>
<h3>固定相位与随机相位的漫反射差值</h3>
{paired_plot(root,confirm)}
<small>横轴为均值面深度在格距中的相位。绿色曲线显示配对差值，减去了全局均值。色带为各相位的 ±2 标准误，橙色虚线为第一谐波。纵轴已放大，百分比相对于固定相位组的平均亮度。</small>"""
    w,h = cfg['width'], cfg['height']
    intro = f'{w} × {h} · {cfg["spp"]} spp · 每组 {w*h*cfg["spp"]:,} 条射线 · 种子 {cfg["seed"]}'
    t = []
    for name,d in stats.items():
        cells = ''.join(f'<td>{percent(d[k]):.4f}% <small>({d[k]["snr"]:.1f})</small></td>'
                        for k in ['diffuse','gloss','depth2','normal_loss'])
        t.append(f'<tr><th>{LABELS[name]}</th><td>{d["cycles"]}</td>{cells}</tr>')
    charts = ''
    for group,title in [(['fixed','random','sparse'],'常用格距 0.5ℓ'),(['coarse','coarse-random'],'放粗格距 2ℓ')]:
        charts+=f'<div><h3>{title}</h3>{chart(images,stats,group,6)}</div>'
    # Vertical binning suppresses Monte Carlo noise without smoothing across x.
    if h%24==0:
        comparison=[]
        for mode in ('fixed','coarse','coarse-random'):
            if comparison:
                comparison.append(np.ones((5,w)))
            comparison.append(np.repeat(images[mode][:,:,6].reshape(24,-1,w).mean(1),4,axis=0))
        gray_png(root/'comparison.png',np.vstack(comparison))
    assets = {}
    for name,a in images.items():
        assets[name] = {}
        for key,k in [('diffuse',5),('gloss',6)]:
            assets[name][key]=gray_png(root/f'{name}-{key}.png',a[:,:,k])
        # Absolute depth over the same physical interval for all methods.
        z = .25+.5*(np.arange(w)+.5)/w+a[:,:,0]*SIGMA*math.sqrt(1.25)
        assets[name]['depth']=gray_png(root/f'{name}-depth.png',(z-.2)/.6)
    cards = ''.join(f'<figure><figcaption>{LABELS[m]}</figcaption><img id="{m}" alt="{LABELS[m]}"></figure>'
                    for m in MODES)
    import json
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tungsten · 倾斜平面的格点相位检验</title>
<style>
body{{margin:auto;max-width:1050px;padding:24px;color:#172f37;font:16px/1.6 system-ui,'Microsoft Yahei',sans-serif;background:#fafbf9}}
h1,h2,h3{{line-height:1.3;letter-spacing:-.02em}}h1{{font-size:clamp(25px,4vw,38px);margin:.35em 0}}
h2{{margin:34px 0 12px;font-size:22px}}h3{{font-size:16px;margin-bottom:0}}
nav{{display:flex;flex-wrap:wrap;gap:6px;position:sticky;top:0;background:#fafbf9;padding:8px 0}}
button{{font:inherit;background:white;border:1px solid #c3cece;padding:6px 14px;border-radius:6px;color:#16353f;cursor:pointer}}
button.on{{background:#0c5f5a;color:white}}
figure{{margin:12px 0}}figcaption{{font-size:14px;font-weight:600}}img{{width:100%;display:block}}
table{{width:100%;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums;background:white}}
td,th{{font-size:14px;text-align:right;padding:9px 10px;border-bottom:1px solid #e0e6e8}}th:first-child{{text-align:left}}
small,footer,svg{{font-size:13px;color:#526570;fill:#526570}}
.grid{{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(375px,100%),1fr))}}
.grid div{{background:white;padding:0 15px;border:1px solid #e4e9eb;border-radius:10px}}
</style><header><small>TUNGSTEN　/　CPU FIRST HIT</small>
<h1>倾斜平面上有周期条纹吗？</h1>{intro}</header>
<p>正交射线沿 −Z 方向穿过平面 μ = (z + 0.5x) / √1.25。倾角 26.565°，σ = {SIGMA:g}，ℓ = {ELL:g}。
从左到右，均值面深度从 0.25 增到 0.75。若固定格点引入周期偏差，0.5ℓ 时应出现 16 个周期，2ℓ 时应出现 4 个。</p>
<h2>格点频率上的变化</h2>
<div style="overflow:auto"><table><tr><th>方法</th><th>周期数</th><th>漫反射</th><th>高光响应</th><th>深度残差二阶矩</th><th>法线偏离量</th></tr>{''.join(t)}</table></div>
<p>百分数为预设频率上第一谐波的振幅除以全图均值。括号中为振幅与复系数标准误之比，标准误由独立图像行估计。接近 1 时，噪声足以解释该振幅。稀疏卷积也在 16 周期处检测，仅作对照。</p>
{note}
<h2>高光响应随相位的变化</h2>
<span style="color:#04736b">● 固定相位</span>　<span style="color:#da602c">● 随机相位</span>　<span style="color:#61789c">● 稀疏卷积</span>
<div class="grid">{charts}</div>
<small>横轴为均值面深度除以格距后的小数部分，纵轴为各相位平均值相对本组均值的偏差。两幅图的纵轴范围不同。</small>
<h2>首碰图像</h2>
<nav><button data-key="gloss">高光响应</button><button data-key="diffuse">漫反射</button><button data-key="depth">首碰深度</button></nav>
<div id="caption"></div>{cards}
<footer><p>求交和法线由 CPU sampleDistance 计算。稀疏卷积中有 {sparse["sparse_zero_replays"]:,} 条射线返回了无效的零距离，探针用原来的稀疏场和步进相位重新夹根。这里使用统一的首碰着色，省略阴影和多次反弹。深度残差为 (t − t₀) n₀,z / σ，法线偏离量为 1 − n·n₀。所有像素使用相同的光照方向 L = (0.8, 0, 0.6)。</p>
<p>两组固定格距都使用平稳单层核。随机相位组将射线原点沿 +Z 平移 U[0,Δ)，同步修正起止距离和深度。所有方法在相同的均值 ±8σ 区间求交。稀疏卷积使用原生 1D 采样，步长 ℓ/32。常规 JSON 的透视相机仅供查看场景。</p></footer>
<script>
const files={json.dumps(assets)};
const info={{gloss:'高光响应采用 max(n·n₀, 0)¹²⁸，放大法线分布的变化。',diffuse:'漫反射显示 max(n·L, 0)，无距离衰减。',depth:'首碰深度 0.2 到 0.8 线性映射到黑白。'}};
function show(k){{for (const [id,data] of Object.entries(files)) document.getElementById(id).src=data[k];
document.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.key===k));document.getElementById('caption').textContent=info[k]}}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>show(b.dataset.key));show('gloss');
</script></html>"""
    (root/'index.html').write_text(html, encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag',default='main')
    report(OUT/parser.parse_args().tag)
