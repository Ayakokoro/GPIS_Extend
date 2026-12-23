# Classic Global 的场参数与追踪

`classic_global` 将 macrofacet 的 `global_pointwise + generalized_gaussian`
过程接入 Tungsten 的 `Medium` 接口。CPU `path_tracer` 直接在追踪候选点根据均值场和核参数计算方向消光，支持体积直接光照和 MIS，无需预先烘焙消光密度或加载相邻的 macrofacet 工程。

## 运行示例

从 Tungsten 工程根目录执行（PowerShell）：

```powershell
cmake -S . -B build -DTUNGSTEN_BUILD_CLASSIC_GLOBAL_TESTS=ON
cmake --build build --config Release --target tungsten classic_global_test classic_global_nonstationary_test --parallel 4
ctest --test-dir build -C Release -R "^classic_global" --output-on-failure
.\build\Release\tungsten.exe -t 4 --spp 32 -d build/classic-global-image data/example-scenes/classic-global/scene.json
```

示例包含球形解析 SDF、介质包围盒、介质内部的镜面三角形和地面。
包围盒使用 `forward` BSDF，`int_medium` 指向 `classic_global`。
内部三角形不设置 `int_medium`/`ext_medium`，反射后继续留在当前介质。
渲染器先求最近三角形交点，再把 `ray.farT()` 之前的有限段交给介质采样。
没有介质事件时到达三角形；反射后以新方向重新计算方向相关消光。

## SDF 梯度

`classic_global` 和 `lattice_cubic_gpis` 在介质对象上共用 `sdf_gradient_mode`。省略时使用原有的 `analytic` 模式。要使用 Xu 的前向差分格式，可将下列字段加入对应的介质对象。

```json
{
  "sdf_gradient_mode": "forward_difference"
}
```

沿世界空间的三个正轴分别计算 `(μ(p + h eᵢ) − μ(p)) / h`。固定步长 `h = 0.001` 与 Xu 的 `TabulatedMean::dmean_da` 一致，独立于射线步长。三线性 VDB 使用求交时的双精度插值场和相同的边界钳位，结果与 Xu 的单精度网格采样可能有舍入差异。

Classic Global 在消光、法线采样和相位 PDF 中使用选定的 SDF 梯度。前向差分可能跨过体素面，网格追踪会使用全局梯度上界，候选点数可能增加。Lattice 的具体行为见[梯度选项](lattice-acceleration.md#sdf-梯度)。

此选项仅改变均值场 μ 的求导。核参数的空间导数由独立选项控制。

## 核参数梯度

`classic_global` 和 `lattice_cubic_gpis` 在介质对象上共用 `kernel_gradient_mode`。默认值 `full` 保留振幅 σ 和相关长度 ℓ 的空间导数。以下设置仅去掉 ∇σ 和 ∇ℓ 两项，仍在各点读取当地的 σ 和 ℓ。

```json
{
  "kernel_gradient_mode": "frozen"
}
```

Classic Global 对程序化核和网格核都使用同一规则。冻结后，归一化梯度均值为 `∇μ / σ`，协方差保留原有单尺度对角项，各向同性时为 `I / ℓ²`。消光、法线采样和相位 PDF 共用这些统计量。振幅界、消光上界和双侧裁剪规则保持原样。可同时设置 `"sdf_gradient_mode": "forward_difference"`。

## Coffee Mug 的 grid_nonstationary 与 3σ 八叉树

`data/example-scenes/classic-global/coffee-mug.json` 直接引用
`gpis-scenes/coffee-mug` 下的 cup-3.vdb、桌面纹理和环境贴图。资产需要在本地存在。
在仓库根目录执行以下命令即可运行示例。

```powershell
.\build\Release\tungsten.exe -t 16 -s 41 -r -d outputs/coffee-global data/example-scenes/classic-global/coffee-mug.json
```

均值使用三线性 VDB SDF。网格核支持各向同性 SE 基核，振幅输入接受 `grid` 或 `variance`。
均值场格点的位置先转换到世界空间，再按振幅网格自己的变换采样。
与 Lattice 共用 `GpisGridParameters`，每个可访问均值格点增加两个 float。
`variance` 通道沿用该场景的振幅约定。令 a 为原网格经 offset 和 scale 换算后的值，
源场的 `surf_vol_amp_separate` 开启后按格点分区。

| 格点 | σ | ℓ |
|---|---|---|
| a < 0.05 | 0.05 a | 0.0025 |
| a ≥ 0.05 | 0.4 a | 0.005 |

分别对两组格点值插值，在跨越阈值的格内连续过渡。这与每个查询点先插值 a 再分类有差别。
示例沿用对照试验的统一浅青镜面材质，分区只影响几何核。
σ 与 μ 保持相同场值单位，ℓ 使用世界空间长度。两者的梯度均由同一插值场解析求出。
默认 `full` 模式下，对于单位方向 w，使用标准正态密度 φ 与累积概率 Φ，可写成

```text
u = μ / σ
g = (∇μ − u ∇σ) / σ
B = (I + 1.5 ∇ℓ ∇ℓᵀ) / ℓ²
Z | F = 0  ~  Normal(g, B)
σt = φ(u) / Φ(u) E[max(−w·Z, 0)]
```

非负振幅和严格正的相关长度是必要条件。σ = 0 且 μ > 0 时按真空处理。
若零振幅与非正均值相遇，高斯消光率可能奇异。可用介质参数 `grid_sigma_floor`
显式设置正的振幅下限，单位与 σ 一致。默认 0，正下限会改变模型。

### 追踪开关

以下字段放在 `type: classic_global` 所在的介质对象内。

| 字段 | 默认值与含义 |
|---|---|
| `tracking_octree` | 默认 false。启用时要求三线性 VDB SDF，支持平稳、程序化和网格核。 |
| `tracking_band_mode` | 关树默认 `none`，开树默认 `exterior`。关树也可显式指定 `exterior` 或 `two_sided` 验证同一个截断模型。开树与 `none` 互斥。 |
| `tracking_band_sigma` | 默认 3。必须为正有限数，记作 k。 |
| `tracking_leaf_size` | 默认 1，可选 1、2、4、8。该值以 SDF 体素为单位，控制叶内振幅上界的取值范围和最小跳过立方体的边长。 |

`exterior` 将 u > k 处的消光置零。`two_sided` 还会移除 u < −k 的内区。
两种截断都引入偏差。特别是 φ(u)/Φ(u) 在负侧并不小，双侧截断可能增加透光。
k 并非整条路径的误差界。要关闭截断，关闭八叉树并将模式设为 `none` 或省略这两个字段。

八叉树复用 Lattice 的有符号层次索引。节点比较均值上下界与覆盖区域内的 σ 上界。
8³ 宏块粗筛后，混合块按叶尺寸收紧振幅上界。边长为 1 时逐体素求界，边长为 2 时按 2³ 体素求界。
程序化渐变取叶的世界空间包围盒两端的最大振幅，覆盖钳制外延的叶回退到全局上界。
网格振幅直接取叶内插值节点的最大值，并应用 `grid_sigma_floor`。
外部仅在 μ_min > k σ_max 时整块跳过，双侧模式再允许 μ_max < −k σ_max。
异号角点不会仅因各自超出 3σ 被当作空体素。叶内继续在候选点执行同一个裁剪判据。
在保留区间内，射线限制到单个三线性体素，沿线均值为三次多项式。
其 Bernstein 控制点及差分约束均值与方向导数，结合核参数的角点范围和梯度界构造消光上界。
必要时二分收紧。各区间共享剩余光学厚度，碰撞使用 delta tracking，阴影使用 ratio tracking。
`tracking_step` 在这条路径上限制每段的最大世界空间长度，默认自动分段。

## shaderball-stationary-27 的对应配置

`gpis-scenes/shaderball/shaderball-stationary-27-classic-global.json` 保留原文件的
程序化 `knob` SDF、变换、`sigma=0.02`、`lengthScale=0.05`、相机、几何和灯光，
默认仍为 512×512、128 spp。使用原来的绿色镜面反射率：

```json
"material": {"type": "mirror", "albedo": [0.15, 0.8, 0.5]}
```

`mirror` 在每次微面反射时乘以固定 RGB `albedo`，与原 `MirrorBsdf` 一致。
Gaussian VNDF、消光和自由程模型保持 classic_global 的定义，直接光照的
`eval` 也乘同一反射率。`conductor` 使用 `eta`、`k` 和 Fresnel；省略
`material.type` 时仍默认 `conductor`，兼容先前的配置。
`force_unit_fresnel` 仅适用于 conductor；白色 mirror 使用 `albedo: 1`。

这份 `knob` 使用单位外部缩放。其锥体项的 Lipschitz 常数为 `sqrt(2)*pi/3`，
底座乘以 `0.7` 后上界约为 `1.037`；其他 SDF 项及平滑布尔运算不会增大该界。
因此配置取 `sdf_lipschitz=1.1`。通用前向差分梯度每个分量至多为该界，
梯度长度至多为 `sqrt(3)*1.1`，配置取 `gradient_bound=2.0` 留出浮点余量。
修改 SDF 或变换缩放后应重新计算这两个界。

```powershell
.\build\Release\tungsten.exe -t 4 -d build/shaderball-classic-global gpis-scenes/shaderball/shaderball-stationary-27-classic-global.json
```

原文件保持不变；新配置的 PNG/EXR 文件名也独立于原场景。

## shaderball 的非平稳 cov / var / ls

可直接运行的配置是 `data/example-scenes/classic-global/shaderball-nonstationary.json`。
工作区另提供同内容的 `gpis-scenes/shaderball/shaderball-nonstationary-classic-global.json`；
`gpis-scenes` 被仓库忽略，因此可追踪的示例保存在 `data/example-scenes`。
它保留 shaderball 的 knob SDF、相机、灯光和绿色 mirror 材质，默认 256×256、32 spp。
covariance 块与 `statue-sparse-conv-ensemble.json` 的第一组 GP 完全相同：

```json
"covariance": {
  "type": "proc_nonstationary",
  "multiResolutionGrid": true,
  "cov": {"type": "squared_exponential", "sigma": 1, "lengthScale": 1},
  "var": {"type": "noise", "noise": "bottom_top",
          "min": 0.05, "max": 0.0016, "start": 0, "end": 0.6},
  "ls": {"type": "noise", "noise": "bottom_top",
         "min": 0.1, "max": 0.032, "start": 0, "end": 0.6}
}
```

```powershell
.\build\Release\tungsten.exe -t 4 -d outputs/shaderball_nonstationary_classic_global data/example-scenes/classic-global/shaderball-nonstationary.json
```

`var` 是振幅乘子 `a(x)`，不是方差本身：`sigma(x) = cov.sigma * a(x)`。
`ls` 是基础长度尺度的乘子，可以是三个轴的正值。当前支持：

- `cov`：各向同性 `squared_exponential`，具有正场方差与正 `lengthScale`。
- `var`：`constant`（如 `{"type":"constant","val":0.02}`），或
  `noise` 的 `bottom_top` / `left_right` / `front_back`。
- `ls`：`constant`（如 `{"type":"constant","val":[0.05,0.08,0.1]}`），或上述轴向 `noise`；
  noise 的标量结果广播到三轴。省略 `var` 或 `ls` 时对应乘子为 1。

沿用 GPIS 的渐变定义：`f(t)=exp((1-t)log(min+1)+t log(max+1))-1`，
`t=clamp((x_axis-start)/(end-start),0,1)`；`min` 和 `max` 是两端的值，允许递减。
参数在世界坐标查询，不随 mean 的物体变换移动。示例在 `y<=0`、`y>=0.6` 各自保持端点值。
区间内部使用解析导数；clamp 外导数为零，端点折面采用外侧零导数约定。
整个参数场必须严格为正；零振幅、零长度尺度、无穷值或无效渐变区间会在准备阶段报错。
`proc_nonstationary` 不支持额外的 `aniso` 字段、`rust` / `sandstone` / 双轴乘积噪声。网格参数使用下述 `grid_nonstationary`。
`multiResolutionGrid` 保留并可往返保存；它是 sparse-convolution 的采样选项，
classic_global 直接使用解析 covariance 的局部统计，不构建多分辨率噪声网格。

令 `s_k(x)` 为三个长度尺度乘子，`m(x)` 为均值 SDF，`ell0=cov.lengthScale`。
默认 `full` 模式对 `proc_nonstationary` 的两点核完整求导并条件于 `F(x)=0`，得到下列统计量。

```text
sigma = sigma0 * a
u     = m / sigma
mu    = (grad m - m * grad log(a)) / sigma
B     = diag(1 / (ell0² * s_k²)) + 0.5 * sum_k [grad log(s_k) grad log(s_k)^T]
G | F=0 = sigma * Z,     Z ~ Normal(mu, B)
sigmaT(x,w) = phi(u) / Phi(u) * E[max(-w.Z, 0)]
```

标量 `ls=s` 广播时，额外协方差项为 `1.5 * grad log(s) grad log(s)^T`。
振幅导数改变条件梯度均值，长度尺度导数改变条件梯度协方差；二者都进入消光与 VNDF。
镜面/导体的 `eval`、`pdf`、`sample` 使用同一局部高斯，Lambert 的 NEE 与 continuation
共享碰撞时抽取的可见法线。现有 GP covariance 的 AD 路径会冻结程序化参数，
因此此处直接使用参数场的解析导数，不调用该冻结参数的混合导数。
常量 `var`、`ls` 会退化到对应的 stationary 结果。

上界先采用保守解析值。shaderball 配置 `sdf_lipschitz=1.1`、`gradient_bound=2.0`。
每段用 Lipschitz 常数得到 `[m_lo,m_hi]`；参数场提供全局值域和全局梯度范数上界。
振幅值域再与段中点的 Lipschitz 球相交，避免每小段都混用整个渐变的两个端点。
若所得范围为 `[a_min,a_max]`，全局参数梯度界为 `A`、`S_k`，则：

```text
sigma_min = sigma0 * a_min; sigma_max = sigma0 * a_max
u_min = m_lo / (m_lo >= 0 ? sigma_max : sigma_min)
M = (gradient_bound + max(abs(m_lo),abs(m_hi))*A/a_min) / sigma_min
V = max_k 1/(ell0²*s_k,min²) + 0.5*sum_k (S_k/s_k,min)²
majorant = phi(u_min)/Phi(u_min) * E[max(-X,0)] * (1+1e-5), X ~ Normal(-M,V)
```

`V` 使用全局尺度下界，每段的 majorant 为常数。delta tracking 和 ratio tracking
共用该上界；不烘焙网格，不用抽样最大值代替上界，违反上界时仍报错。
这版优先保证保守性；极小 `var` 或 `ls` 会增加 tracking 成本。

`classic_global_nonstationary` 测试通过原始两点 covariance 的有限差分独立核对条件统计，
并覆盖参数导数、常量退化、JSON 往返、上界、有限射线生存概率与 ratio tracking、
VNDF/PDF 归一化及 Lambert 共享法线。`classic_global_nonstationary_render` 使用该 shaderball
场景做 64×64、2 spp 渲染，检查内部异常以及 EXR 像素有限、非负且非全黑。

与当前 GPIS 渲染器的对照配置为 `data/example-scenes/classic-global/shaderball-nonstationary-gpis.json`。
使用 3D global ensemble（`single_realization=false`、`1D_sampling=false`），
mean、covariance、绿色镜面材质及其余场景元素与 classic_global 相同。
以下工作流统一随机种子、分辨率和 spp，并记录线性 HDR、半样本噪声及步长敏感性：

```powershell
python -B tools/surface_compare/nonstationary_shaderball.py render --stage final
python -B tools/surface_compare/nonstationary_shaderball.py render --stage step_base --size 64 --spp 64 --modes sparse_3d_global
python -B tools/surface_compare/nonstationary_shaderball.py render --stage step_half --size 64 --spp 64 --step .005 --modes sparse_3d_global
& C:/Users/user/miniconda3/envs/gaussian_splatting/python.exe -B tools/surface_compare/nonstationary_shaderball.py report
```

报告位于 `outputs/shaderball_nonstationary_compare/comparison.html`。出图使用现有
`figures.py` 的 Matplotlib/Pillow 环境。32 spp 图用于外观比较，不代表收敛真值。
GPIS 的多分辨率稀疏卷积近似与当前省略参数导数的法线求值也会影响图像，
因此相同 cov/var/ls 配置下的差异不能全部归因于路径历史相关性。

## 使用已有 VDB SDF

保留原场景的相机、灯光、几何和包围盒；将对应 medium 改为下面的结构。
`name` 保持与包围盒的 `int_medium` 一致，SDF 路径相对于场景输入目录。

```json
{
  "name": "gp",
  "type": "classic_global",
  "gaussian_process": {
    "type": "standard",
    "mean": {
      "type": "tabulated",
      "grid": {
        "type": "vdb",
        "file": "scene_sdf.vdb",
        "density_name": "sdf",
        "density_scale": 1,
        "emission_name": "",
        "normalize_size": false,
        "request_sdf": false,
        "interpolate": "linear",
        "integration_method": "raymarching"
      }
    },
    "covariance": {
      "type": "squared_exponential",
      "sigma": 0.001,
      "lengthScale": 0.002828427
    }
  },
  "material": {"eta": [0.2, 0.9, 1.1], "k": [3.9, 2.5, 2.2]},
  "max_bounces": 64
}
```

这里的 `density_name` 是 Tungsten 原有 Grid 接口的通道名参数，读取内容仍是 SDF。
`integration_method` 是底层 Grid 配置；本 medium 使用自己的在线 tracking，
不调用 Grid 的密度积分。旧 medium 的 `density`、`sigma_a`、`sigma_s`、
`phase_function`、`transmittance` 应移除；不适用的这些字段会报错，避免静默改变模型。
`material.force_unit_fresnel: true` 可用于白炉测试。
积分器设为 `path_tracer`，`use_cuda_gpis: false`。

## Lambert 微材质与粗糙几何对照

`classic_global` 和 `global_conditional` 也支持
`"material": {"type": "lambert", "albedo": 0.9}`。此时先按碰撞处的通量加权
梯度分布抽取一次法线，再围绕该法线进行余弦半球散射。NEE 与延续策略共享这次
法线观测，使用条件于该法线的余弦 PDF 做 MIS；conditional 的两个分支还保留
同一个未归一化梯度作为起点观测。消光与距离采样不随材质改变。

粗糙平面与解析圆底 U 槽的复现实验见 `tools/surface_compare/rough_geometry.py`。
默认使用 Lambert 微材质，`--material mirror` 可生成镜面对照。U 槽程序化函数
`rounded_u_groove` 的局部均值为 `1 - sqrt(x*x + min(y,0)^2)`，沿 z 延伸；
缩放到半径 R 时同时设置 `transform.scale=R` 和均值的 `scale=R`，以保留世界空间距离。
圆底与直壁连接处法线连续；空腔中轴仍是距离场的中轴，不是表面棱线。

```powershell
python -B tools/surface_compare/rough_geometry.py render --stage final --size 128 --spp 128
python -B tools/surface_compare/rough_geometry.py validate --stage final
python -B tools/surface_compare/rough_geometry.py report --stage final
```

渲染需要 NumPy，出图还需要 Matplotlib 和 Pillow。输出在
`outputs/rough_geometry_compare/final/comparison.html`，包含同侧与对侧 75° 掠射光平面、
侧上方照明 U 槽，以及 GPIS 步长和计算域敏感性。修改材质或其他参数时使用新的
`--stage`，以免混用现有结果。

高分辨率比较使用可断点续渲的工作流：

```powershell
python -B tools/surface_compare/rough_geometry_quality.py check-resume
python -B tools/surface_compare/rough_geometry_quality.py run --size 512
```

输出入口为 `outputs/rough_geometry_compare/high_quality_512/comparison.html`，
`status.json` 记录当前进度。先以 64×64、64 spp 检查 GPIS 的 0.002→0.001 步长
及计算域扩大后的变化；正式图固定使用 0.002 步长。三场景、三模式统一从 64 spp
逐档加倍，全部九张完成一档后才发布该档比较。正式验收至少 1024 spp，同时要求：

- 全图及中央半幅平均亮度的约 95% 采样区间半宽不超过均值的 0.5%。
- 使用统一增益的显示图，独立奇偶样本半图估计的逐像素噪声 RMS 不超过 0.01
  （显示值范围 0–1）。
- 当前与上一档的线性亮度在 32×32 分区上的变化 RMS，不超过当前全图均值的 1%。

最多到 8192 spp；达到上限仍不满足时明确标记未收敛。这里只检查固定数值设置下的
蒙特卡洛采样稳定性，不能据此宣称有限步长、有限计算域或稀疏卷积近似没有偏差。
相邻 spp 档共享已有样本，不是独立重复实验。

任务复制并校验渲染器和 DLL，避免后续编译影响长任务。每五分钟保存原生检查点；
中断后重跑相同命令会续算，已完成的各档图像保持独立。修改分辨率或参数时指定新的
`--stage`。原生续渲验证比较三种模式的 16→32 spp 和直接 32 spp，要求最终图、
两个半样本图及方差图逐项一致。报告需要 Matplotlib 和 Pillow；脚本使用本机
`gaussian_splatting` Python 环境出图。

只调整正式图分辨率时，可以复用已完成的低分辨率数值核验，例如：

```powershell
python -B tools/surface_compare/rough_geometry_quality.py run --size 256 --reuse-numerics-from high_quality_512
```

复用前会检查全部九次数值渲染的场景、渲染器版本、样本数、随机种子和文件哈希；
正式图会按新分辨率重新采样。后续续跑应使用同一条命令，保留复用来源参数。

## 保留的数学模型

令 `m(x)` 为 SDF，`sigma` 为场标准差，`g(x) = grad m(x)`，
`C = Cov(grad F, grad F)` 为平稳核在零距离处的混合二阶导数。
对单位传播方向 `w`：

```text
rho(x)     = phi(m/sigma) / (sigma * Phi(m/sigma))
A(x,w)     = E[max(-w.G, 0)],   G ~ Normal(g(x), C)
sigmaT(x,w)= rho(x) * A(x,w)
```

不归一化 `g(x)`，不投影掉法向梯度方差。这是 global_pointwise 模型。
镜面与导体散射按 `max(-w.G,0)` 加权的三维高斯梯度抽样，归一化后得到可见法线并反射。
这两种材质的 `eval`、`pdf`、`sample` 使用同一个 Gaussian NDF；精确 VNDF proposal
使散射权重仅剩材质反射率（导体 Fresnel 或镜面 albedo）。没有跨射线 GP 条件历史。

距离采样使用 delta tracking，阴影透射率使用 ratio tracking。
默认的平稳和程序化核路径通过 SDF 的 Lipschitz 上界得到最小均值，再计算消光上界。网格核以及开启窄带的三线性 SDF 使用下述逐格解析上界。
`tracking_step` 是世界空间分段长度，默认自动选择，只影响效率。
透射率很小时使用无偏俄罗斯轮盘。

## SDF、协方差及实现范围

- 自动求界：`spherical`、`linear`、`homogeneous` 均值，以及线性插值的 VDB SDF。
- VDB 在内存中复制一份原始 SDF 值并扫描边差，得到保守梯度界；这不是密度烘焙。
  值和梯度由同一三线性插值实时计算，包含变换、scale、offset 和边界 clamp。
  因此梯度与 Tungsten 通用 `TabulatedMean` 的固定 `0.001` 前向差分会有差别。
  额外内存与 SDF 包围盒中的体素数成正比，目前尚未优化为稀疏访问。
- 其他均值需显式提供 `sdf_lipschitz` 和 `gradient_bound`（世界坐标单位），
  分别约束均值变化和实际梯度求值器。不能直接假定变换后的 SDF 梯度长度为 1。
- 平稳协方差必须可微，且得到有限正场方差与正定梯度协方差。
  已验证 squared-exponential；允许满足上述条件的其他平稳核。
  非平稳协方差支持上文的 `proc_nonstationary` 和 `grid_nonstationary` 配置。
  不支持 `conditioning_data`、`embed_cov`、其他非平稳核、退化梯度分布或 `volume: true`。
- 必须有有限介质边界；到无限环境的射线需要先经过包围盒出口。
  VDB 超出采样域沿用已有 Grid 的 clamp 语义，介质的空间范围由包围盒确定。
- 当前不提供边缘化的自由程 PDF、BDPT/MLT 路径反演或 CUDA kernel。
  这些接口会明确报错，不会把 tracking 中的辅助权重当作 BDPT 所需 PDF。
  位置独立于方向的 `sigmaS(p)`/`sigmaT(p)` 也不适用，应调用 `extinction(p,w)`。

测试覆盖高斯尾部数值、方向相关消光、未归一化梯度、有限区间碰撞概率与解析积分、
ratio tracking 均值、VNDF 样本与独立方向积分、白炉权重、JSON 往返，
以及仅含 SDF 通道的 VDB 变换/插值/梯度。
另外有真实镜面三角形 + SDF 介质的渲染回归；检查渲染日志中的内部异常，
因为 Tungsten 捕获单条路径异常后仍可能以进程成功状态结束。
