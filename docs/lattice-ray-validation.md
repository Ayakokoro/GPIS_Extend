# GPIS 沿线协方差、首次碰撞和法线验证

这两项实验只检查一维随机场及其在 CPU 求交中的表现。第一项使用合成参数，第二项在真实追踪路径的输入上独立重放。没有图像误差或计时指标。

## 构建与复现

从 sparse-conv-gpis-tungsten 根目录运行。以下命令复用已有的 Windows Release 构建、OpenVDB、Python 3 和 NumPy 环境。实验目标默认不参与普通构建。Bounded 的附加目标通过 CMake 注入，不改它的渲染源码。

~~~powershell
cmake -S . -B build -DTUNGSTEN_BUILD_LATTICE_CUBIC_TESTS=ON
cmake --build build --config Release --target lattice_convergence sparse_se_convergence scene_ray_validation --parallel 8
cmake -S bounded-gpis -B build/bounded-gpis-release "-DCMAKE_PROJECT_Tungsten_INCLUDE=$((Get-Location).Path)/tools/surface_compare/bounded_ray_validation.cmake"
cmake --build build/bounded-gpis-release --config Release --target bounded_ray_validation --parallel 4
python -B tools/surface_compare/dense_ray_reference_test.py
python -B tools/surface_compare/ray_metrics_test.py
~~~

如果没有配置 Bounded，可以在射线驱动中传入 --no-bounded。--lattice-only 只对比 Lattice 和稠密参考。

### 最小示例

~~~powershell
python -B tools/surface_compare/lattice_convergence.py
python -B tools/surface_compare/validate_rays.py --scene plane=gpis-scenes/tilted-plane/lattice.json --paths 128 --rays 12 --samples 512
python -B tools/surface_compare/ray_report.py plane
~~~

用 --scene 标签=路径 传入已有的 lattice_cubic_gpis 场景，可以重复传入。资产相对路径按输入文件所在目录解释。原生场景需要有有限的 GP 介质边界、支持的三线性 VDB 均值、可区分的介质名和 CPU 路径追踪器支持的相机与资产。标准各向同性 SE 和网格参数场做单层测试。全为程序化非平稳介质时增加两种双层测试。Bounded 的转换器支持标量常数以及 bottom_top、left_right 坡道。其他参数表示可用 --lattice-only。所有方法比较同一个输入均值。

对仓库自带的 Dragon、Chess-set、Statue、Coffee-mug、Shaderball 入口，驱动也会识别 benchmark_lattice_acceleration.py 列出的原始 ensemble 路径，复用该工具的三线性转换。Dragon 和 Shaderball 需要已有的转换后 VDB，烘焙方法见该工具开头。只有转换后的 Lattice 场景负责抽路径。任意外部着色器、隐式函数或其他 GP 格式需先转为支持的介质。

### 本次正式数据

三场景分别从已有三线性输入生成。路径和种子保存在各目录的 rays.json，capture.json 是解析成绝对路径后的快照。重跑同名标签会替换其实验文件。更换标签会更换随机种子。也可指定 --out 指向新目录。

~~~powershell
$dragon = 'dragon=outputs/dragon-dyadic-cpu/legacy-41-1024-32/scene.json'
$cloud = 'cloud=D:/projects/Falcor/build/BoundedSparseMix/tri/cloud-dual-256-64/scene.json'
$chess = 'chess=D:/projects/Falcor/build/BoundedSparseMix/tri/chess-dual-256-64/scene.json'
python -B tools/surface_compare/lattice_convergence.py --draws 32768 --sparse
python -B tools/surface_compare/validate_rays.py --scene $dragon --scene $cloud --density 256 --spacing 0.5
python -B tools/surface_compare/validate_rays.py --scene $chess --density 32 --spacing 0.5
python -B tools/surface_compare/validate_rays.py --scene $dragon --scene $cloud --scene $chess --stage step-check
python -B tools/surface_compare/ray_report.py dragon cloud chess
~~~

默认每个场景 512 条相机路径、24 个分层抽样的射线段、每段每方法 2048 次实现。--paths、--rays、--samples、--seed 可调整。--density 指每个局部最短相关长度的目标参考间隔数，--cap 是偶数间隔上限，默认 24576。--spacing 是 Lattice 的无量纲格距比例。--step 是 Sparse 和 Bounded 固定步进的世界单位设置，默认 0.01。step-check 复用同一批射线与种子，只把两种离散步进的设置除以四。--workers 控制 Python 参考进程数，--threads 控制 C++ 重放并发数。

--stage prepare 只记录和生成场景、剖面与规格。--stage dense、replay、single、mix25、dyadic、sparse、bounded 从已有规格运行对应部分。只有 prepare 和默认 all 重新读取场景和采样参数。更换参数后请使用独立目录，或完成整套重跑后再生成报告。

## 实验一　固定相位的核收敛

取各向同性平稳 SE、沿线变宽 SE、双层 2.5 倍和双层 2 倍。双层使用各自的连续目标。对固定射线，写作

\[
  G_h(t)=\sum_j a_j(t)z_j,\quad
  G'_h(t)=\sum_j a'_j(t)z_j,\qquad z_j\sim\mathcal N(0,1).
\]

这里的系数包含 CPU 核支撑、卷积、尺度混合和分段 Hermite 重建。不同层用独立的系数索引。若 \(A(t)\) 的两行是这两个系数向量，离散协方差块为 \(A(t)A(s)^\top\)。与连续核和偏导比较时，每项误差除以两端对应连续标准差的乘积。257 个起点和 5 种点距用于 RMSE。单独的图示点不进入该平均值。步长比例为 2、1、0.5、0.25，另用 5ℓ 支撑半径检查截断影响。

每种核每个步长另取 32768 次 CPU 样本。图中的椭圆表示二维高斯的 95% 等概率区域。抽样误差与系数 Gram 的离散误差分别检查。输出目录为 outputs/gpis-validation/convergence，包含 index.html、可单独使用的 SVG、逐项 CSV、原始 draws.bin 和指标 JSON。

### 平稳 SE 的 Sparse Conv 1D 对照

使用 --sparse 额外生成稀疏卷积对照。若只重新绘图，运行 python -B tools/surface_compare/lattice_convergence.py --sparse --reuse。输出目录中 sparse_se_0.5.svg 默认展示间隔 0.5ℓ，交互页还提供 0.1ℓ、1ℓ 和 2ℓ。sparse_se.csv 同时包含样本统计和解析期望。sparse_se.bin 按每格脉冲数、实现、间隔、场值与沿线导数顺序存储本机端序 float64。

此处固定 σ = ℓ = 1。对同一实现使用相同 RayInfo 在所有位置调用原生 evaluateValue 与 evaluateGradient，取沿射线的梯度分量。使用 UNI、无起点观测，世界坐标 t = 0.84。左列是固定相位 Lattice h = 0.5。其余各列在局部坐标每格均匀抽取 N 个随机位置和独立 ±1 权重，N 依次为 1、3、10、30。局部格宽和支撑半径 R = 3，世界格宽为 3ℓ/√2。各列没有按计算量对齐。

令 \(r=(s-t)/\ell\)，\(a=\max(0,R-|r|/\sqrt{2})\)，\(c=\exp(-r^2/2)\)，\(E=\operatorname{erf}(a)\)。积分时只保留共同支撑，脉冲的轴向导数按 CPU 窗内表达式求值。按场值和轴向导数排列的理论交叉二阶矩为

\[
 c\begin{pmatrix}
 E & -rE\\
 rE & (1-r^2)E-2a\exp(-a^2)/\sqrt{\pi}
 \end{pmatrix}.
\]

该矩阵对所有正整数 N 相同。若 \(m_{p,j}\) 是第 j 格一个带符号脉冲对固定位置的未归一化 p 阶矩，独立求和后场值的超额峰度为
\(\sum_j(m_{4,j}-3m_{2,j}^2)/(N(\sum_j m_{2,j})^2)\)。它随观测位置在格内的相位变化，在本次位置约为 \(-1.508/N\)。有限 N 时，按理论协方差绘制的高斯 95% 椭圆不保证恰好覆盖 95% 的实际样本。实测覆盖率和白化半径的 KS 距离都使用全部样本。

## 实验二　固定射线重放

### 记录与抽样

在启用诊断的 blocking CPU 路径中，求交前记录起点、单位方向、搜索区间、介质和可用的起点观测。采集维持原场景的几何裁剪设置，打开独立路径随机采样。每个场景前 16 条路径同时关闭记录重跑，逐项核对颜色与下一次随机数。该检查仅用于确认记录没有扰动随机路径。

相机、次级和阴影射线按介质与是否存在起点条件进一步分层。层间循环分配名额，层内均匀无放回抽取，选择过程不看本段是否命中。总体加权时每条射线用该层候选数除以抽取数。依赖上一段完整噪声的续段、全梯度继承、非零观测或向内起点、无效区间另计。生产中的向外条件化从零开始搜索，原 near 如有变动保存在 original_near。重放用浮点射线，导出的参考剖面用双精度位置，二者会有舍入差。

### 连续目标

沿线位置为 \(x(t)=o+t\omega\)。一维白噪声卷积使用

\[
 b_t(u)=\frac{(2/\pi)^{1/4}}{\sqrt{\ell(t)}}\exp[-(t-u)^2/\ell(t)^2],\qquad
 F(t)=\mu(t)+\sigma(t)\int b_t(u)\,dW(u).
\]

单层的连续核为

\[
 k(t,s)=\sigma(t)\sigma(s)
 \sqrt{\frac{2\ell(t)\ell(s)}{\ell(t)^2+\ell(s)^2}}
 \exp\left[-\frac{(t-s)^2}{\ell(t)^2+\ell(s)^2}\right].
\]

双层用独立尺度白噪声。尺度序列 \(\ell_j=\ell_0 q^j\)，局部取夹住目标宽度的两层。线性宽度插值系数除以二范数得到 \(w_j(t)\)，其余为零。相应目标为

\[
 k_q(t,s)=\sigma(t)\sigma(s)\sum_j w_j(t)w_j(s)
 \exp\left[-\frac{(t-s)^2}{2\ell_j^2}\right].
\]

\(q=2.5\) 使用基础核宽度作为锚点，\(q=2\) 使用最短平台。两种连续目标通常都与单层有差异。报告支持在各自目标和统一单层目标间切换。

参考实现用自适应 Gauss–Legendre 积分构造高斯因子，保留 6.5ℓ 支撑，在整段共享系数。与重放的三次分段及脉冲选择相互独立。若起点条件为 \(F(0)=0,F'(0)=v>0\)，将两条线性观测转换到系数空间，正交化后投影高斯样本。之后在密集网格上取首次符号变化并做局部插值。第一格即回碰时用已知导数和两端值构造二次近似。未条件化的射线若从负侧开始则找首个向上穿越。横向梯度保留参数变化响应，补充各向同性随机分量。该约定只验证沿线求交下的梯度补全。

### 判读指标

每个目标核每条射线生成两批独立等量样本。第一批作为参考，第二批检查有限抽样波动。每个样本在细网格和隔点网格共享高斯系数。checks.json 中的 max_empirical_cdf_change、max_step_in_basis、gradient_sign_mismatch 分别记录网格敏感性、相对最细活跃基核的步长和插值梯度符号异常。步长减半的经验差异不构成严格误差界。

按射线计算距离 CDF，未命中为正无穷。首个几何候选即使被散射阶段拒绝，也保留合法距离。失败样本单列并从估计分母排除。Sparse 旧求根的零距离回退计为失败。分布比较包含 KS、命中率绝对差和归一化截尾 Wasserstein-1，最后一项等于整段透射率绝对差的积分除以段长。只对有限入射梯度比较方向余弦、轴向导数、梯度长度、法线和距离联合分布，每组至少需 32 个入射样本。后两项用 32 个固定投影方向计算切片 Wasserstein-1。

正式重放关闭 Lattice 的裁剪和自适应跳过，Sparse 使用 UNI 一维模式，Bounded 使用 fast 1D 的混合核、关闭 SVO 与下界跳过。两个原生离散方法保留各自的起点和根定位逻辑。它们相对连续目标的误差包含有限脉冲、步进、起点和梯度规则的共同影响。

### 数据入口

- outputs/gpis-validation/index.html 为离线交互报告。每个面板从内嵌数据绘制，表格使用全部样本。
- population.json、rays.json 记录候选总体、分层名额、射线输入与配置。profiles.bin 为逐射线拼接的 uint32 间隔数及其后 N+1 行、每行 16 个小端 float64，列次序为距离、均值、幅度、长度、对应的三个三维梯度、射线方向。
- 各方法的 CSV 记录每次实现的距离、未归一化梯度和状态。reference 子目录的 NPZ 保存细、粗网格距离与细网格梯度。
- metrics.csv、summary.csv、strata.csv 分别给出逐射线、整体和分组结果。P90 按射线计算。法线缺失的行不进入相应平均。

## 本轮结果

表中是射线等权平均的首碰 KS。每列都以该列自己的连续目标为参照。Sparse 和 Bounded 用 2.5 倍连续混合目标，步长 0.01。括号中为步长 0.0025。独立重复列对应连续混合目标。

| 场景 | 单层 | 2.5 倍 | 2 倍 | 稠密独立重复 2.5 倍 | Sparse 1D | Bounded 1D |
|---|---:|---:|---:|---:|---:|---:|
| Dragon | 0.0080 | 0.0090 | 0.0076 | 0.0103 | 0.0761 (0.0684) | 0.0403 (0.0340) |
| Cloud | 0.0168 | 0.0149 | 0.0141 | 0.0149 | 0.0669 (0.0679) | 0.0237 (0.0269) |
| Chess-set | 0.0130 | 0.0126 | 0.0126 | 0.0127 | 0.0489 (0.0258) | 0.0390 (0.0224) |

改为统一单层目标后，2.5 倍与 2 倍的平均 KS 分别为 Dragon 0.0452 与 0.0406，Cloud 0.0926 与 0.0549，Chess-set 0.0434 与 0.0404。Cloud 的稠密 2.5 倍独立重复对单层参考也达到 0.0922。目标核变化能解释这里的大部分差异。

每场景 24 条中的有效法线射线数有限。按 2.5 倍连续目标，三场景分别为 7、16、13 条。相应 Lattice 法线 SW₁ 为 0.0122、0.0177、0.0232，稠密重复为 0.0120、0.0178、0.0204。全体 72 条中有 36 条带起点条件。原生 Sparse 两种步长分别出现 445 和 363 个失败样本，各自总计 147456 次重放。其余方法没有失败样本。Chess-set 的 r023 达到了参考网格上限，最粗处步长为最细活跃基核的 0.332 倍，整段采样的均值至少为局部幅度的 91 倍，两套参考网格均无命中。以上结论只覆盖本批射线。
