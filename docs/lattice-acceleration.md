# Tungsten CPU Lattice GPIS 加速

## 入口和兼容性

在 `lattice_cubic_gpis` 的同一条 CPU 路径中实现。入口为 [LatticeCubicGpisMedium.cpp](../src/core/media/LatticeCubicGpisMedium.cpp)。直接光可见性、主路径和 Renewal+ 后续飞行共享遍历。原先的 `sparse_conv_noise`、CUDA SE 后端、独立的 `adaptive_function_space_gaussian_process` 仍使用各自的算法。基准脚本在输出目录生成场景副本。

原来已经有三线性 SDF 的分段三次限制、Hermite 噪声、条件化、16³/8³ 宏块、保守裁剪、全局正侧 3σ、相邻噪声段的端点缓存和三次下穿求根。保留旧场景的默认选项，新增概率近似必须显式启用。下面给出可合并到单层介质对象的配置片段。

```json
{
  "type": "lattice_cubic_gpis",
  "correlation_context": "renewal+",
  "lattice_spacing_in_ell": 0.5,
  "kernel_radius_in_ell": 3.0,
  "geometry_pruning": true,
  "geometry_pruning_mode": "three_sigma",
  "lattice_band_sigma": 3.0,
  "lattice_octree": true,
  "lattice_leaf_size": 1,
  "lattice_node_sigma": 6.0,
  "lattice_adaptive_steps": 4
}
```

| 字段 | 默认 | 用途 |
|---|---:|---|
| `sdf_gradient_mode` | analytic | 设为 `forward_difference` 可按 Xu 的世界空间步长 0.001 对 SDF 做前向差分 |
| `kernel_gradient_mode` | full | 设为 `frozen` 时仅去掉振幅和相关长度的空间导数 |
| `geometry_pruning` | true | 关闭会禁用空间裁剪和自适应预测，保留计算缓存 |
| `geometry_pruning_mode` | conservative | 保守模式使用有限系数界。three_sigma 允许概率性跳过 |
| `lattice_band_sigma` | 3 | three_sigma 使用的均值带宽倍数。调大可检验尾部裁剪的影响 |
| `lattice_octree` | false | three_sigma 下构建两侧稀疏掩码。关闭时保留原来的全局正侧判定 |
| `lattice_leaf_size` | 1 | 八叉树叶节点的边长，单位为 SDF 体素，可选 1、2、4、8。叶节点的覆盖范围同时决定局部振幅上界和最小跳过区域。 |
| `lattice_node_sigma` | 0 | 大于零时开启节点自适应。数值是噪声导数 RMS 的倍数，越大越保守。需要 three_sigma |
| `lattice_adaptive_steps` | 0 | 单层内可取 0、2、4。2 使用有限系数余量，4 启用 4→2→1 概率预测。4 需要 three_sigma |
| `lattice_spacing_in_ell` | 0.5 | 单层的固定世界格距 Δ = 0.5 ℓmin。跳步时不改变格距、相位或随机系数的编号 |
| `kernel_radius_in_ell` | 3 | 单层卷积在局部 ℓ 单位下的支撑半径。它和场的 3σ 均值带宽独立 |
| `lattice_multiresolution` | false | 选取两层独立平稳噪声，按局部相关长度加权，默认沿用 2.5 倍尺度 |
| `lattice_dyadic` | false | 需同时开启 `lattice_multiresolution` 并使用 `proc_nonstationary`。启用 2 倍嵌套格点，层级从场景的实际最短相关长度开始 |

### CPU 二进制多分辨率格点

在双层介质中加入 `"lattice_dyadic": true`。两层共享本次自由程的弧长原点，独立生成随机系数。第 j 层使用 ℓⱼ = 2ʲ ℓmin 和 Δⱼ = `lattice_spacing_in_ell` × ℓⱼ。细层的偶数结点与粗层结点重合，奇数结点取粗层三次曲线的中点。遍历只需要细层边界以及参数折点和尺度切换点，混合端点值和导数后仍用 Hermite 三次求交。

此开关同时改变层级倍率和锚点，可能改变混合协方差。Dragon 的旧尺度为 0.0256、0.064、0.16、0.4，二进制尺度为 0.0316、0.0632、0.1264、0.2528。双层默认支撑半径为 3/√2 倍各层相关长度，可用 `multires_kernel_radius_in_ell` 统一指定。保持 `lattice_adaptive_steps` 为 0。

用同一台 CPU 对照两种设置，分别将以下命令的 `--two-level` 和 `--dyadic` 传给基准脚本。每个种子输出一个独立的 32 spp 图像，比较外观时先在线性空间合并种子。

```powershell
python tools/benchmark_lattice_acceleration.py --cases dragon --modes octree --width 1024 --spp 32 --threads 24 --seeds 41 73 --two-level --output outputs/dragon-legacy
python tools/benchmark_lattice_acceleration.py --cases dragon --modes octree --width 1024 --spp 32 --threads 24 --seeds 41 73 --dyadic --output outputs/dragon-dyadic
```

## SDF 梯度

在单层或双层介质对象上添加 `"sdf_gradient_mode": "forward_difference"` 即可启用。与 [Classic Global](classic-global.md#sdf-梯度) 共用设置。三线性插值、分段三次求根、几何裁剪和噪声核保持原样。

对 SDF 的三个世界坐标分量做前向差分。交点法线的轴向分量由差分梯度在射线上的投影加上噪声多项式的斜率得到，横向分量也使用差分梯度。转向和 Renewal+ 条件化沿用相同的梯度约定。跨过折点时，差分法线可能与精确过零方向不一致，朝外的一般下穿命中会被拒绝。

## 核参数梯度

在介质对象上单独设置 `"kernel_gradient_mode": "frozen"`，或与 `sdf_gradient_mode` 组合使用。默认 `full` 保留 ∇σ 和 ∇ℓ 两项。单层、双层和网格核在 `frozen` 下仍按位置取 σ 和 ℓ，保留原有的噪声场值、插值曲线、随机梯度方差和裁剪界。

设噪声场为 N，参数梯度贡献为 `R = (∂N/∂σ) ∇σ + (∂N/∂ℓ) ∇ℓ`。计算命中法线和转向观测时，横向均值不再加入 R，沿射线的导数从原有曲线斜率中扣除 R 在射线方向的投影。Renewal+ 在新射线起点按同一规则约束导数。求交仍使用完整的几何斜率。平稳核的结果不受此开关影响。

条件化完成后，在起点一次求出场值、完整斜率和所需的参数偏导，缓存场值和斜率供第一段求交复用。此时无需预先计算右端点或横向方差。起点恰好落在尺度分界面时，几何斜率仍取新射线出射侧的值。双层 `frozen` 在命中或转向时，若 σ 和 ℓ 沿射线的导数都为零，可直接计算横向标准差，跳过两层噪声值的查询。

## 空间遍历与自适应

1. **双侧区域跳过。** [GpisSdfGrid.cpp](../src/core/media/GpisSdfGrid.cpp) 先用 8³ 宏块的振幅上界粗筛，再按 `lattice_leaf_size` 对混合块细分。单层和双层格点都使用同一规则。搜索下穿时仅跳过均值下界大于 kσₘₐₓ 的正侧区域，搜索上穿时仅跳过均值上界小于 −kσₘₐₓ 的负侧区域。k 由 `lattice_band_sigma` 指定。

   叶边长为 1 时，按单个体素求振幅上界。边长为 2 时，8 个体素共用该 2³ 叶的上界，均值范围覆盖全部 27 个插值节点。粗界已足以证明能跳过时直接复用该判定。程序化振幅按叶的世界空间包围盒求界，覆盖钳制外延的叶使用全局上界。参数网格与 SDF 共用索引和钳制范围，直接取叶内插值节点的最大振幅。

   建树时只对混合块分配正负侧位掩码，每块 128 字节。4³ 与 2³ 子树分别对应 64 位和 8 位。大于 8³ 的同号父节点合并，在子块中记录可直接跳出的祖先尺度。遍历时只查掩码。关闭八叉树时沿用旧宏块。
2. **跨体素跳步。** 令 s 为搜索侧符号，H 为当前节点内有向均值最大下降幅度，Lm 为沿射线的下降率上界。求使 `min(Lm d,H) + Ln d < s F(t)` 成立的距离。当前噪声段使用三次噪声的一阶导数曲线的 Bézier 控制值界定 Ln。8³ 子节点按覆盖的振幅和相关长度计算局部噪声导数估计，16³ 父节点取子节点最大值。越过当前段时采用导数统计余量，条件化影响范围内额外计入系数修正的范数。落点取实际体素面。对局部 ℓ 远大于全局 Δ 的程序化场，还可依当前 8³ 宏块的均值下界和局部参数变化界直接跨越若干完整格距，落到原格点。不跨参数导数折点。
3. **体素内预测。** [LatticeIntervalPredictor.hpp](../src/core/math/LatticeIntervalPredictor.hpp) 从实际有限卷积模板预计算端点条件下的中点和四分点权重。检查内部值和左右两个三次 Bézier 控制点，未通过时回退。适用于一个均值体素中、宽度固定且匹配预计算模板、已离开出生修正支撑的完整区间。变化振幅使用乘积法则 `N′ = σ′ W + σ W′`。跨宽度变化区、折点、小段或没有预计算模板时直接求细段。双层格点支持掩码和段内实际导数跳过，拒绝单层预测器。
4. **求交与复用。** 随机系数以绝对格点编号寻址，滑动环形窗口从 128 槽按需增长至 65,536 槽。缓存常宽模板、体素角点和面时间。参数网格的共享面可复用一次卷积，同时保留两侧各自的梯度。所有需要距离的候选段仍由原来的三次多项式求首根。只查遮挡时找到第一个有效单调根区间即可提前返回。
5. **条件化。** 起点采用原 Renewal+ 残差观测，保留入射符号、转向、透明延续和详细求交中的修正。无需等完整出生支撑退出才开始查询八叉树。零幅值平台直接退化为均值场，零幅值且轴向幅值导数非零时使用非零的单个观测方向。

三倍标准差只是概率裁剪，四步预测使用 4.25 倍残差标准差，跨段导数估计同样有风险。三者都不能保证整条射线无漏交。严格回归使用 `off` 和 `conservative`，近似误差分别对比 `octree` 与 `off`、`both` 与 `octree`。

## 场景与比较口径

- `native-stationary`、`native-varying` 使用 [原生 Lattice 样例](../data/example-scenes/lattice-cubic-gpis/README.md)，直接沿用原 GP、材质、相机和 0.005 间距 SDF。需要样例说明中的本地 VDB。
- `dragon` 使用自带 `dragon-sparse-conv-ensemble.json` 里的程序化参数，原二次插值均值使用已有的 519×263×263 世界空间线性 SDF，间距 0.0078125。可以用 `--dragon-mean` 指定其他离线重采样结果。
- `shaderball` 使用原场景的平稳参数和 0.01 间距的线性 SDF。`shaderball-short` 只把相关长度改到 0.002，专用于测试体素内长区间预测。
- `chess-set` 保留黑白两组 VDB、振幅降到零的变化场和 Ir 导体颜色。导体的可选 `albedo` 乘到 Fresnel 权重，缺省为白色。
- `coffee-mug` 直接读 `cup-3.vdb` 的均值和方差通道。[GridLatticeRayField.hpp](../src/core/media/GridLatticeRayField.hpp) 在均值网格顶点求原始振幅和相关长度，再三线性插值。原先的表面与体积分界阈值在格内被平滑，使用单层格点与统一的主镜面材质。这个变体只适合比较同一转换下的算法。
- `statue` 可选择加载两个 1024 VDB，需足够内存存放两套稠密均值和加速结构，脚本采用常量 GP 材质。

## 复现

从 Tungsten 根目录运行。需要有 OpenVDB 的 Release 构建、Python 3.10+ 和 NumPy，生成图表另需 Matplotlib。

```powershell
cmake --build build --config Release --target tungsten lattice_gaussian_noise_test nonstationary_lattice_noise_test lattice_multires_covariance cubic_downcrossing_test lattice_first_hit_probe lattice_cubic_grid_test lattice_cubic_medium_test --parallel 4
ctest --test-dir build -C Release -R "lattice|cubic_downcrossing" --output-on-failure
python -B tools/benchmark_lattice_acceleration.py --output outputs/lattice-acceleration/paired --cases dragon shaderball shaderball-short --width 192 --threads 12 --spp 1 --seeds 41 73 137 --modes off legacy octree nodes adaptive both
python -B tools/benchmark_lattice_acceleration.py --output outputs/lattice-acceleration/profile --cases dragon shaderball shaderball-short --width 96 --threads 12 --spp 1 --seeds 41 --modes off legacy octree nodes adaptive both conservative --lattice-info
python -B tools/check_lattice_first_hits.py --output outputs/lattice-acceleration/first-hits --five-sigma
python -B tools/summarize_lattice_acceleration.py outputs/lattice-acceleration/paired outputs/lattice-acceleration/profile --output outputs/lattice-acceleration/report --sheet --difference off --gain 8
```

`legacy` 为原先的全局单侧裁剪，`octree` 为双侧层次掩码，`nodes` 和 `adaptive` 分别在 octree 上开启节点跳步和体素内预测，`both` 同时打开两者。用 `--band-sigma 5` 可以放宽粗筛，用 `--two-level --cases dragon --modes off legacy octree nodes` 可复测双层。

脚本输出场景副本、命令、各次渲染的线性 RGB PFM、PNG、日志、CSV 和 JSON。净时取渲染器的 Render time，进程总耗时还包括资产加载、建树和写图。计数器通过 `TUNGSTEN_LATTICE_STATS=1` 或 `--lattice-info` 单独启用。默认每个像素的每个样本独立重置随机数。`--tile-sampling` 复现旧版按图块共用随机数的行为，单个路径的长度变化可能扰动同图块其他像素。以配对种子的时间比中位数计算加速比。相同种子下的图像差异含多次反弹的路径分歧，无法直接换算为首碰漏交率。

`check_lattice_first_hits.py` 另用 Tungsten 的 `lattice_first_hit_probe` 对单介质场景直接比较距离。每个轴取负向边界上的 10×10 条平行射线，向内发射，每条使用 8 个相同编号的独立实现。分别报告命中转未命中、未命中转命中，以及共同命中中距离差超过 10⁻⁵ 世界单位的数量。这个测试只测未条件化首段。

## 本机验证记录

在 Core i9-13900HX 上用 Windows Release、12 个渲染线程、1 spp 和独立像素随机数做完整路径追踪。固定 Δ = 0.5 ℓmin，所有单层场使用 3ℓ 的卷积支撑。下表单位为秒，均为净渲染时间，不含场景加载、预处理和写图。前 3 行取种子 41、73、137 的中位数，后 2 行仅测种子 41。各模式使用同一版可执行文件，legacy 列包含本次共用的计算缓存。

| 场景 | 图像大小 | 关闭裁剪 | 原全局 3σ | 双侧八叉树 | 树和节点跳步 | 树和体素内预测 | 全开 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dragon | 192×96 | 0.945 | 0.159 | 0.102 | 0.123 | 0.127 | 0.124 |
| Shaderball | 192×192 | 1.483 | 0.276 | 0.196 | 0.254 | 0.247 | 0.220 |
| Shaderball，ℓ = 0.002 | 192×192 | 7.696 | 0.849 | 0.492 | 0.457 | 0.425 | 0.418 |
| CoffeeMug | 128×171 | 2.327 | 1.894 | 0.788 | 0.745 | 1.210 | 1.203 |
| ChessSet | 32×16 | 46.785 | 45.227 | 46.930 | 5.836 | 未单测 | 5.703 |

- Dragon 和常规 Shaderball 的采样格距相对体素较大，体素内容不下多个完整间隔。只开八叉树的实测净时最短。短相关场有更多完整区间，体素内预测的收益更明显。
- ChessSet 只有两个 16×16 渲染图块，线程利用率很低。局部相关长度和全局最短长度差距大，跨格点跳步有效。此处 7.93× 是相对原全局裁剪的单次时间比。它受画面尺寸、射线路径、硬件负载和调度影响。
- CoffeeMug 上全开预测的净时比只开树长。节点跳步的净时最短，而计入加载和建树后，只开树的总耗时为 5.59 秒，节点跳步为 5.73 秒。建议根据是否重复渲染、是否能摊销建树成本选配置。
- 以上场景在同一双侧掩码下，全开与只开树的线性 RGB 图像逐像素一致。与关闭裁剪相比，三组 192 像素宽场景的像素变化数依次为 28 / 55,296、106 / 110,592、851 / 110,592。CoffeeMug 和 ChessSet 的单次低分辨率图像均未检测到差异。

另对两个原生 Lattice 场景直接加载原 609³ 三线性 VDB，以 128 像素宽、1 spp、种子 41 做兼容性检查。平稳和非平稳样例的 octree 与 both 图像均相同。相对 legacy 分别有 73 和 5 个像素变化。完整进程用了约 36 至 50 秒，净渲染只有约 0.04 至 0.13 秒。这批单次检查包含编译期间的系统负载，不能用于估计稳定加速比。另测双层 Dragon，关闭裁剪与 legacy 一致，octree 与 nodes 一致，两组之间相差 1 个像素。Statue 没有实测。

固定射线独立验证如下。每组 2,400 次查询，以关闭裁剪的同一格点实现为参考。位置变化计数只包括共同命中的射线。

| 场景 | 参考命中数 | 3σ 命中变未命中 | 3σ 未命中变命中 | 3σ 距离变化 > 10⁻⁵ | 最大绝对偏差 | 5σ 命中状态或距离变化 |
|---|---:|---:|---:|---:|---:|---:|
| Dragon | 279 | 0 | 0 | 0 | 0 | 0 |
| Shaderball | 754 | 0 | 0 | 1 | 0.314545 | 0 |
| Shaderball，ℓ = 0.002 | 777 | 1 | 0 | 5 | 0.114048 | 0 |

在固定 3σ 掩码后，开关两项自适应得到的首碰记录在全部 7,200 个样本中一致。5σ 的结论限于这批样本，无法据此保证误差为零。对几何误差敏感的实验建议保留关闭裁剪或保守模式的配对参考。

补充场景可用下列命令。运行后，`outputs/lattice-acceleration/report` 含逐模式耗时、误差表和差分图，`first-hits` 含每条射线的距离和汇总表。

```powershell
python -B tools/benchmark_lattice_acceleration.py --output outputs/lattice-acceleration/paired-grid --cases coffee-mug --width 128 --threads 12 --spp 1 --seeds 41 --modes off legacy octree nodes adaptive both
python -B tools/benchmark_lattice_acceleration.py --output outputs/lattice-acceleration/paired-chess --cases chess-set --width 32 --threads 12 --spp 1 --seeds 41 --modes off legacy octree nodes both
python -B tools/benchmark_lattice_acceleration.py --output outputs/lattice-acceleration/native --cases native-stationary native-varying --width 128 --threads 12 --spp 1 --seeds 41 --modes legacy octree both
python -B tools/benchmark_lattice_acceleration.py --output outputs/lattice-acceleration/two-level --cases dragon --width 128 --threads 12 --spp 1 --seeds 41 --modes off legacy octree nodes --two-level
python -B tools/summarize_lattice_acceleration.py outputs/lattice-acceleration/paired outputs/lattice-acceleration/paired-grid outputs/lattice-acceleration/paired-chess --output outputs/lattice-acceleration/report --sheet --difference off --gain 8
```

## 倾斜平面的固定相位检验

`tools/surface_compare/tilted_plane.py` 在 `gpis-scenes/tilted-plane` 生成一个共享的三线性 OpenVDB 均值场以及 `lattice.json`、`coarse.json`、`sparse.json`。用 Tungsten 直接打开可查看透视预览。只生成场景时给脚本加 `--setup-only`。

正交实验调用各自的 CPU `sampleDistance`，取首次命中的位置与法线，关闭自适应步进和 3σ 裁剪，所有方法均在均值 ±8σ 的同一段内求交。平面为 μ = (z + 0.5x)/√1.25，σ = 0.00625，ℓ = 0.0625。沿 −Z 方向投射平行射线，均值面的深度从 0.25 扫到 0.75。单层平稳场在 Δ = 0.5ℓ 和 2ℓ 时分别扫过 16 和 4 个格距。随机相位通过平移非条件射线原点实现，保持世界空间求交区间与深度基准不变。

在已配置 OpenVDB、OpenEXR、TBB 和 nlohmann_json 的 Windows 构建目录中运行以下命令。报告脚本需要 NumPy。

```powershell
cmake -S . -B build -DTUNGSTEN_BUILD_LATTICE_CUBIC_TESTS=ON
cmake --build build --config Release --target resample_sdf_mean tilted_plane_probe --parallel 8
python -B tools/surface_compare/tilted_plane.py
python -B tools/surface_compare/tilted_plane.py --tag confirm --modes fixed random --seed 73 --spp 1024
python -B tools/surface_compare/tilted_plane_report.py
```

`outputs/tilted-plane/main/index.html` 提供正交首碰图、各相位曲线和预设频率上的第一谐波振幅。漫反射取 max(n·L, 0)，高光响应取 max(n·n₀, 0)¹²⁸，统计不含阴影和多次反弹。`columns.csv` 和 `metrics.json` 保存列统计及各项测量。`comparison.png` 从上到下为 0.5ℓ 固定、2ℓ 固定、2ℓ 随机的高光响应，按行分组平均以降低噪声。

稀疏卷积用 1D 和 ℓ/32 步长。原有插值回退逻辑偶尔会返回区间外的 t = 0。探针在这种情况下用相同的随机场、步进起点与步长重新定位第一个变号区间，再二分求根并重新计算法线。重算次数记录在 `sparse-counts.json`。该处理仅在探针内生效。
