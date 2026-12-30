# TLE 卫星碰撞预警多级粗筛与 Orekit 精算系统

本项目是一个面向学习与工程验证的 **Python + Orekit** 卫星碰撞预警原型：仅基于公开 TLE 数据，以 **All-vs-All（全对全编目自筛）** 为核心（同时支持 `--primary` **One-vs-All** 主星子集模式），通过 **四级粗筛漏斗** 快速剔除不可能交会的卫星对，再将少量候选交会窗口送入 **Orekit 13.1（`orekit-jpype`）** 精算最近接近时刻（TCA）、最小交会距离、RTN 相对位置差以及 2D 碰撞概率（`Alfano2005` $P_c$ 与 `Alfriend1999Max` $P_{c,\max}$）。

> **重要免责声明（参考 `NASA-SP-20205011318 Rev 2`, Vol 2 Appendix E & M）**  
> 公开 TLE/SGP4 数据**不包含误差协方差矩阵**，且在 LEO > 500 km、历元至 72 小时预报区间内的典型理论/拟合误差约 **600 m–3 km**（Hejduk et al. 2013/2015）。本程序中的 $P_c$ 与 $P_{c,\max}$ 基于显式假设的经验 RTN 协方差模型计算，**仅用于算法学习、粗筛预过滤与态势感知演示，绝不可直接用于真实航天器机动规避决策**。

---

## 1. 工程流程总览（Mermaid 流程图）

```mermaid
flowchart TD
    A["输入：公开 TLE 数据<br/>(CelesTrak / SatNOGS 缓存)"] --> B["Stage 0：TLE 解析与有效性体检<br/>• 模 10 校验和 / 格式检查<br/>• 偏心率 e ≥ 0.99 剔除<br/>• 近地点高度 < 120 km 剔除<br/>• 历元年龄 |epoch - t_ref| > 120 h 剔除并记录样例<br/>• SGP4 初始化报错剔除 / 重复 NORAD 去重"]
    B --> B1["记录 Stage0Stats 日志与 JSON/CSV 报告"]
    B --> C{"筛查模式"}
    C -- "All-vs-All (默认)" --> D["Stage 1：Apogee-Perigee 近远地点高度筛<br/>排序扫描线 + np.searchsorted<br/>按径向包络 [r_p - Δ, r_a + Δ] 剔除永不重叠对"]
    C -- "One-vs-All (--primary)" --> D
    D --> E["Stage 2：Hoots 轨道交线几何筛<br/>k = w1 × w2, sin(I_rel) = ||k||<br/>计入弧段半宽与 J2 进动 (Ω̇, ω̇) 安全余量"]
    E --> E1{"I_rel ≤ 0.5° 或 e ≥ 0.7 ?"}
    E1 -- "是（近共面/高偏心特殊轨）" --> F
    E1 -- "否（一般交叉椭圆轨）" --> E2{"+k 与 -k 两交点处径向间隙均 > d_tol ?"}
    E2 -- "是" --> X1["剔除（几何不可交会）"]
    E2 -- "否" --> F["Stage 3：三维均匀时空网格索引<br/>• 仅推演活跃卫星 (sgp4 SatrecArray C 内核)<br/>• 动态边长 L_cell = d_thresh + 2·max||v||·Δt/2 + margin<br/>• int64 无冲突坐标键 + 同格及 13 正向半空间邻格<br/>• 立即与 Stage 1–2 允许对集合求交"]
    F --> G["Stage 4：Smart Sieve 局部保守剪枝与合并<br/>• 线性外推最近距离 d_lin（钳制于 ±Δt/2）<br/>• 扣除二体引力差加速度余量 0.5·(μ/r1² + μ/r2²)·(Δt/2)²<br/>• 连续命中合并为候选窗 [t_start - Δt, t_end + Δt]"]
    G --> G1{"连续命中时长 > 20 min ?"}
    G1 -- "是" --> G2["标记 long_term=True"]
    G1 -- "否" --> H
    G2 --> H["Stage 5：Orekit 13.1 精算引擎 (orekit-jpype)<br/>• EME2000 统一参考系 TLEPropagator<br/>• 窗内粗扫 + Brent 连续优化求解精确 TCA 与 d_min<br/>• 计算主星 RTN 相对位置 (ΔR, ΔT, ΔN)"]
    H --> H1{"long_term 或 v_rel < 0.1 km/s ?"}
    H1 -- "是（编队/对接/GEO 共位）" --> H2["标记 NON_SHORT_TERM<br/>跳过 B 平面 Pc/Pc_max (置 None)"]
    H1 -- "否（短期高速交会）" --> H3["经验 RTN 协方差旋至 EME2000 并相加<br/>投影至 2D B 平面并特征分解至主轴<br/>调用 Orekit Alfano2005 (Pc) 与 Alfriend1999Max (Pc_max)<br/>+ Python 数值积分/解析上界交叉核对<br/>+ NASA 稀释区判定 (d_M < √2) & 风险分级"]
    H2 --> OUT["输出：控制台汇总表 + JSON / CSV 报告"]
    H3 --> OUT
```

---

## 2. 快速开始与环境安装

### 运行环境
- Python `>= 3.11`（本项目在 **Python 3.12.16** 验证）
- OpenJDK `>= 17`（本项目使用 **OpenJDK 21**）
- 推荐包管理器：`uv`

```bash
cd conjunction_screening
uv venv
uv pip install "orekit-jpype>=12.0" sgp4 numpy scipy requests pytest
```

### 准备 `orekit-data.zip`（首次运行前执行一次）
Orekit 需要地球定向参数（EOP）与闰秒等基础数据才能执行 TEME ↔ EME2000 与 UTC 转换：
```bash
mkdir -p data
.venv/bin/python -c "
import orekit_jpype as orekit, os
orekit.initVM()
from orekit_jpype import pyhelpers
os.chdir('data')
pyhelpers.download_orekit_data_curdir()
"
```

### 运行 All-vs-All 筛查（约 1,000 颗分层抽样卫星）
```bash
# 使用本地已缓存的 TLE 文件（如 data/satnogs.tle 或 data/active.tle）
PYTHONPATH=src .venv/bin/python -m conjunction.cli \
    --tle-file data/satnogs.tle \
    --sample-size 1000 \
    --duration-hours 24 \
    --step-seconds 20 \
    --threshold-km 10 \
    --radius-m 20 \
    --max-age-hours 120 \
    --top-k 20

# 若需直接从 CelesTrak 下载最新 active 分组（注意 CelesTrak 限制同分组 2 小时内不可重复拉取）
PYTHONPATH=src .venv/bin/python -m conjunction.cli --download --group active --sample-size 1000
```

### 运行 One-vs-All 主星预警模式
```bash
PYTHONPATH=src .venv/bin/python -m conjunction.cli \
    --tle-file data/satnogs.tle \
    --sample-size 1000 \
    --primary 46496 \
    --top-k 10
```

### 运行单元测试与多规模基准测试
```bash
.venv/bin/pytest -v
.venv/bin/python scripts/benchmark_scaling.py
```

---

## 3. 各阶段算法原理与数学公式详解

### Stage 0：TLE 解析与有效性体检（`src/conjunction/tle_loader.py`）
依次执行 6 项体检并记录 `Stage0Stats`（同时写入日志与 JSON 报告）：
1. 行长度、行首编号及第 69 列**模 10 校验和**检查；
2. 偏心率检查：剔除 $e \ge 0.99$（避免抛物/双曲线及极端退化轨道）；
3. 近地点高度检查：由开普勒第三定律 $a = (\mu / n^2)^{1/3}$ 计算 $r_p = a(1-e)$，剔除 $r_p - R_E < 120\text{ km}$ 的已再入/即将再入目标；
4. **历元年龄检查**：剔除 $|\text{epoch} - t_{\text{ref}}| > 120\text{ h}$ 的过期或异常未来历元 TLE，并在日志和 JSON 报告中记录总数与前 10 条样例（含 NORAD、名称、历元 UTC 及偏差小时数）；
5. `sgp4.api.Satrec.twoline2rv` 初始化与历元点试推演验证；
6. 重复 NORAD 去重（保留历元距离参考时刻更近者）。

### Stage 1：Apogee-Perigee 近远地点高度包络筛（`src/conjunction/filters/apogee_perigee.py`）
每颗卫星在预报窗口内的地心距 $r(t)$ 受限于扩展径向壳层 $[r_p - \Delta_i,\; r_a + \Delta_i]$，其中安全余量：
$$\Delta_i = \frac{d_{\text{thresh}} + \Delta_{\text{extra}}}{2} + e_i \cdot 50 + \frac{|\text{age}_i| + T_{\text{dur}}}{24} \cdot 2 \quad (\text{km})$$
将所有卫星按有效近地点升序排列后，对每个索引 $k$ 使用 `np.searchsorted` 在 $O(N \log N + K_1)$ 时间内一次性找出所有满足 $r_{p,m}' \le r_{a,k}'$ 的重叠对（All-vs-All）；在 One-vs-All 模式下直接向量化比较主星与全部卫星，复杂度降至 $O(|P|\cdot N)$。

### Stage 2：Hoots 轨道交线几何筛（`src/conjunction/filters/hoots_geometry.py`）
基于 Hoots, Crawford & Roehrich (1984) 经典几何预筛思路：两颗非共面椭圆轨道只有在**轨道面交线** $\mathbf{k} = \hat{\mathbf{w}}_1 \times \hat{\mathbf{w}}_2$（$\|\mathbf{k}\| = \sin I_{\text{rel}}$）附近才可能接近。

为保证**零漏检**，代码对朴素交线距做了三层保守修正：
1. **近共面退化保护**：$I_{\text{rel}} \le 0.5^\circ$ 时直接放行；
2. **高偏心/深空 SDP4 保护**：任一轨道 $e \ge 0.7$ 时直接放行；
3. **有限弧段半宽 + $J_2$ 长期进动余量**：
   $$\Delta u_{\text{arc},i} = \arcsin\!\left(\min\!\left(1,\; \frac{d_{\text{tol}}}{r_{p,i}\sin I_{\text{rel}}}\right)\right)$$
   $$\dot{\Omega}_i = -\frac{3}{2} J_2 \left(\frac{R_E}{p_i}\right)^2 n_i \cos i_i, \qquad \dot{\omega}_i = \frac{3}{4} J_2 \left(\frac{R_E}{p_i}\right)^2 n_i (5\cos^2 i_i - 1)$$
   $$\Delta u_i = \min\!\left(\pi,\; \Delta u_{\text{arc},i} + |\dot{\omega}_i|\Delta t_{\max,i} + \frac{|\dot{\Omega}_1 - \dot{\Omega}_2|}{\sin I_{\text{rel}}}\Delta t_{\max,\text{pair}}\right)$$
   分别在 $+\hat{\mathbf{k}}$ 与 $-\hat{\mathbf{k}}$ 两个交点的 $\pm\Delta u_i$ 弧段内求椭圆半径极值区间 $[r_{\min}, r_{\max}]$，仅当**两个交点处的径向区间间隙都 $> d_{\text{tol}}$** 时才剔除。

### Stage 3：三维均匀时空网格索引（`src/conjunction/filters/spatial_grid.py`）
- **仅对 Stage 2 幸存对涉及的活跃卫星**使用 `sgp4.api.SatrecArray`（C 内核向量化）按时间块推演 TEME 位置/速度；
- **全轨道域动态网格边长**：不硬编码 LEO 速度，而在每个时间步按活跃目标实际最大速度实时计算：
  $$v_{\text{rel},\max}(t_k) = 2\max_i \|\mathbf{v}_i(t_k)\|, \qquad L_{\text{cell}}(t_k) = d_{\text{thresh}} + v_{\text{rel},\max}(t_k)\cdot\frac{\Delta t}{2} + \Delta_{\text{grid}}$$
  （例如真实数据含 HEO 卫星时自动升至 `19.83 km/s`），保证任意在 $[t_k - \Delta t/2, t_k + \Delta t/2]$ 内距离 $\le d_{\text{thresh}}$ 的目标对在 $t_k$ 时必落于**同一格或相邻 26 格**内；
- 采用 **21 位/轴的 `int64` 无冲突坐标键** + **同格 + 13 个正向半空间邻格**遍历（避免重复检查），并立即与 Stage 1–2 允许的 `uint64` pair key 集合求交。

### Stage 4：Smart Sieve 保守下界剪枝与窗口合并（`src/conjunction/filters/smart_sieve.py`）
对 Stage 3 命中的每个 $(i, j, t_k)$ 快照，设 $\mathbf{r} = \mathbf{r}_2 - \mathbf{r}_1$、$\mathbf{v} = \mathbf{v}_2 - \mathbf{v}_1$：
$$\tau^* = \operatorname{clip}\!\left(-\frac{\mathbf{r}\cdot\mathbf{v}}{\|\mathbf{v}\|^2},\; -\frac{\Delta t}{2},\; +\frac{\Delta t}{2}\right), \qquad d_{\text{lin}} = \|\mathbf{r} + \mathbf{v}\,\tau^*\|$$
$$a_{\text{rel},\max} = \frac{\mu}{\|\mathbf{r}_1\|^2} + \frac{\mu}{\|\mathbf{r}_2\|^2}, \qquad d_{\text{lb}} = \max\!\left(0,\; d_{\text{lin}} - \frac{1}{2}a_{\text{rel},\max}\left(\frac{\Delta t}{2}\right)^2\right)$$
仅保留 $d_{\text{lb}} \le d_{\text{thresh}} + \Delta_{\text{sieve}}$ 的命中步，将同一对在相邻步（间隔 $\le 1$ 步）的命中合并为窗口 `[t_start - Δt, t_end + Δt]`。连续命中时长超过 `20 min` 的窗口标记 `long_term=True`（伴飞/对接/GEO 共位）。

### Stage 5：Orekit 精算、坐标系转换与 2D 碰撞概率（`orekit_engine.py` & `probability.py`）
- **坐标系统一**：粗筛使用 `sgp4` 输出的 **TEME**，Stage 5 在 Orekit `TLEPropagator` 中统一转换至 **EME2000** 惯性系（避免两引擎混用参考系；米级差异远小于十公里粗筛阈值）。
- **亚毫秒 TCA 优化**：在候选窗内先做自适应密集粗扫定位极小区间，再调用 Brent 有界优化（`xatol = 1e-4 s`）求解精确 `TCA` 与 `d_min`，并输出主星 **RTN** 坐标系下的 $(\Delta R, \Delta T, \Delta N)$ 分量。
- **非短期交会防护**：若 `long_term=True` 或 $v_{\text{rel}} < 0.1\text{ km/s}$，B 平面法向病态、短期线性穿越假设失效，标记为 `NON_SHORT_TERM` 并跳过 $P_c$ / $P_{c,\max}$ 计算。
- **经验 RTN 协方差模型**（可配置，单位 m）：
  $$\sigma_R = 100 + 2|\Delta t_h|, \qquad \sigma_T = 500 + 30|\Delta t_h|, \qquad \sigma_N = 100 + 2|\Delta t_h|$$
  经正交矩阵 $M = [\hat{\mathbf{R}}, \hat{\mathbf{T}}, \hat{\mathbf{N}}]$ 旋至 EME2000 并假设两星统计独立相加：$P_{\text{rel}} = P_1 + P_2$。
- **B 平面投影与主轴对角化**：法向 $\hat{\mathbf{z}} = \mathbf{v}_{\text{rel}} / \|\mathbf{v}_{\text{rel}}\|$，投影得 $\mathbf{b}\in\mathbb{R}^2$ 与 $C_B\in\mathbb{R}^{2\times 2}$，特征分解得到主轴坐标 $(x_m, y_m)$ 与标准差 $(\sigma_x, \sigma_y)$。
- **Orekit 13.1 概率计算与边界保护**：
  - `org.orekit.ssa.collision.shorttermencounter.probability.twod.Alfano2005`（与 Foster 1992 2D 高斯硬球圆盘积分等价）；
  - `org.orekit.ssa.collision.shorttermencounter.probability.twod.Alfriend1999Max`（$P_{c,\max} = \frac{R^2}{e\,\sigma_x\sigma_y\,d_M^2}$）；实测中当 $d_M \approx 0$ 时 Orekit 内部公式值会超过 `1.0` 并抛出 `MathIllegalArgumentException`，代码已显式捕获并安全钳制到物理上界 `1.0`；
  - 同步计算纯 Python 极坐标 Gauss-Legendre 数值积分与解析 $P_{c,\max}$ 进行交叉核对。

---

## 4. NASA CA 手册（`NASA-SP-20205011318 Rev 2`, 2026-08）最佳实践对照

| 手册章节 | 核心最佳实践 | 本项目落实情况 |
|---|---|---|
| Vol 2 **Appendix E** | TLE/SGP4 缺乏协方差，LEO > 500 km 误差约 600 m–3 km；适合**候选预筛与态势感知**，不应单独用于规避机动 | ✅ 写入报告/控制台免责声明，并定位为粗筛原型；Stage 0 强制过滤超 120 h 过期 TLE |
| Vol 1 **§6 (p.44–46)** | 工业界通用机动参考阈值 **$P_c \ge 10^{-4}$** 或 **$d_{\min} < \text{HBR}$**；黄色关注参考 $10^{-7}$ | ✅ `nasa_risk_level` 按 `HIGH` / `MEDIUM` / `LOW` 分级 |
| Vol 2 **Appendix M.4–M.5** | **概率稀释区（Probability Dilution Region）**：当协方差过大（$d_M < \sqrt{2}$）时低 $P_c$ 不代表安全，可用 `MaxPc` 辅助保守预警 | ✅ 自动输出 `in_dilution_region` 标记与 `DILUTION_WATCH` 预警级别（$d_M < \sqrt{2}$ 且 $P_{c,\max} \ge 10^{-4}$） |
| Vol 2 **Appendix N.2** | 统一 **HBR** 概念、B 平面直线穿越短期交会假设、提示 $R > 4\sigma_x$ 数值积分边界 | ✅ 实现 `NON_SHORT_TERM` 保护、输出 `hbr_exceeds_4sigmax` 标记、交叉核对 `Alfano2005` 与极坐标 Gauss-Legendre 积分 |
| Vol 2 **Appendix I / N.3 / O** | 协方差真实性检验（Realism）、3D $N_c$ 非短期交会概率、碰撞后果/碎片评估 | ℹ️ 属真实业务级 SP 星历系统范畴，本原型留作进阶扩展方向 |

---

## 5. 真实数据验证结果（1,000 颗在轨卫星）

### 5.1 数据源与 Stage 0 体检统计
验证运行于 `2026-12-30T06:02:11Z`。由于测试时 CelesTrak 对 `GROUP=active` 触发 2 小时重复下载限频（HTTP 403），程序自动使用 **SatNOGS API** 获取的 **1,701 颗源自 Space-Track.org 的最新真实 TLE**（更新于 `2026-12-30T04:47Z`，缓存于 `data/satnogs.tle`）。

| Stage 0 统计项 | 数量 | 说明 |
|---|---:|---|
| 原始解析记录 | 1,701 | 完整目录条目 |
| 格式 / 校验和错误 | 85 | 自动剔除 |
| **历元超龄（`\|Δt\| > 120 h`）** | **176** | 如 `43823(+140.4h)`, `59051(+169.5h)`, `46458(+178.2h)`, `64095(+181.2h)`, `39260(+212.5h)` |
| 高偏心率（`e >= 0.99`）/ 低近地点（`< 120 km`） | 0 / 0 | 本批次无此类异常 |
| 重复 NORAD 去重 | 30 | 保留历元更近者 |
| **保留有效卫星** | **1,410** | 按轨道区域分层抽样 **1,000 颗**用于验证 |

1,000 颗分层抽样分布：`LEO_LOW=684`, `LEO_MID=251`, `LEO_HIGH=32`, `GEO=16`, `MEO=11`, `HEO=6`。

### 5.2 All-vs-All 全流程漏斗统计（24 h, `Δt=20 s`, 阈值 `10 km`, `HBR=20 m`）

| 阶段 | 输入规模 | 输出规模 | 单级过滤率 | 耗时 |
|---|---:|---:|---:|---:|
| Stage 1 近远地点筛 | 499,500 对 | 126,759 对 | **74.62%** | 0.005 s |
| Stage 2 Hoots 几何筛 | 126,759 对 | 87,460 对 | **31.00%** | 0.090 s |
| Stage 3 三维时空网格 | 1,000 活跃星 × 4,321 步 | 258,740 命中步 | 邻格检查仅 1.60M 对步* | 11.884 s (推演 1.828 s + 哈希 9.175 s) |
| Stage 4 Smart Sieve | 258,740 命中步 | 6,725 步 → **899 窗** | **97.40%** | 0.035 s |
| Stage 5 Orekit 精算 | 899 窗 | 867 短期（625 阈值内）+ 32 非短期（28 阈值内） | — | 4.751 s |
| **合计** | — | — | — | **粗筛 12.132 s / 总计 16.883 s** |

*\*理论暴力全对全对比次数为 $499{,}500 \times 4{,}321 \approx 2.16 \times 10^9$ 对步，Stage 3 仅检查约 `1.60 × 10^6` 邻格对步（减少 **~1,350×**）。*

### 5.3 Top 10 短期交会样例

| 主星 NORAD | 副星 NORAD | TCA (UTC) | `d_min` (km) | `v_rel` (km/s) | `Pc (Alfano2005)` | `Pc_max` | 稀释区 | NASA 分级 |
|---:|---:|---|---:|---:|---:|---:|:---:|---|
| 46496 | 57203 | 2026-12-31T00:16:57Z | 0.104 | 11.05 | `7.132e-04` | `4.798e-03` | YES | `HIGH` |
| 57172 | 63235 | 2026-12-31T04:29:55Z | 0.245 | 15.04 | `1.426e-03` | `3.950e-03` | YES | `HIGH` |
| 62701 | 69882 | 2026-12-30T17:31:32Z | 0.404 | 14.98 | `6.618e-04` | `7.261e-04` | NO | `HIGH` |
| 43880 | 48274 | 2026-12-30T21:38:19Z | 0.425 | 11.83 | `1.231e-04` | `1.454e-04` | NO | `HIGH` |
| 49256 | 62406 | 2026-12-30T21:09:49Z | 0.604 | 14.93 | `3.769e-05` | `2.369e-04` | NO | `MEDIUM` |
| 67293 | 68409 | 2026-12-30T18:42:52Z | 0.956 | 14.95 | `2.947e-06` | `1.515e-04` | NO | `MEDIUM` |
| 64565 | 68481 | 2026-12-31T01:03:22Z | 1.031 | 14.67 | `3.227e-08` | `5.971e-05` | NO | `LOW` |
| 56953 | 64893 | 2026-12-30T21:10:39Z | 1.096 | 15.16 | `4.489e-09` | `8.467e-05` | NO | `LOW` |
| 57175 | 62400 | 2026-12-31T01:04:36Z | 1.215 | 13.70 | `1.865e-05` | `7.935e-05` | NO | `MEDIUM` |
| 37179 | 56954 | 2026-12-30T21:47:14Z | 1.221 | 12.17 | `3.713e-10` | `2.401e-05` | NO | `LOW` |

> **典型教学现象**：真实样本中 `43189–67232`（`d_min = 1.814 km`）的 `Pc = 1.258e-04`（`HIGH`），而距离更近的 `42837–63237`（`d_min = 1.392 km`）却只有 `Pc = 1.140e-13`（`LOW`）——直观印证了 **NASA 手册 Appendix E Figure E-1** 的结论：仅靠最小距离无法替代结合协方差几何的碰撞概率评估。

### 5.4 正确性交叉验证汇总
- **真实 LEO 防漏检对比**（250 颗真实卫星、6 小时窗口、`2 s` 密集暴力真值）：检出全部 **4/4** 真实交会，**0 漏检**（漏斗保留 11 对供 Orekit 精算去伪）。
- **概率模型数值一致性**（全部 867 次真实短期事件）：Orekit `Alfano2005` 与纯 Python 极坐标 Gauss-Legendre 积分最大绝对误差 `8.015e-09`，最大相对误差（$P_c > 10^{-12}$）`6.352e-06`；全部事件满足 $0 \le P_c \le P_{c,\max} \le 1$。
- **B 平面正交性与 TCA 精度**：全部 867 次短期事件中 $|b_{\text{miss}} - d_{\min}|$ 最大差值仅 **0.046 m**。
- **One-vs-All 一致性**：`--primary 46496` 耗时 `2.784 s` 精算输出与 All-vs-All 中 `46496–57203` 事件逐位一致。
- **单元测试**：16/16 全部通过（`pytest -v`）。

---

## 6. 步长权衡实验与 30,000 目标粗筛耗时评估

### 6.1 粗筛步长权衡（N = 1,000 真实卫星，24 h，10 km 阈值）

| 步长 `Δt` | 步数 | 平均网格边长 (km) | 邻格检查对步 | 命中步数 | 合并短期窗 | SGP4 推演 (s) | 空间哈希 (s) | 总粗筛耗时 (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 s | 8,641 | 96.1 | 912,970 | 232,291 | 802 | 3.427 | 15.742 | 19.910 |
| **20 s (默认)** | **4,321** | **177.3** | **1,601,292** | **258,846** | **892** | **1.632** | **9.477** | **11.971** |
| 30 s | 2,881 | 258.4 | 2,295,785 | 293,373 | 1,072 | 1.113 | 7.605 | 9.649 |
| 60 s | 1,441 | 501.9 | 4,170,387 | 407,290 | 2,085 | 0.574 | 6.591 | 8.770 |

> 步长从 20 s 放大到 60 s 虽减少粗筛约 3.2 s，但平均网格边长暴增至 `501.9 km`，进入 Stage 5 Orekit 精算的窗口数从 **892 飙升至 2,085**，总耗时反而增加。**`20 s`** 是兼顾粗筛速度与精算压力的甜点。

### 6.2 多规模实测曲线（`Δt = 20 s`, 24 h, 单核）

| 卫星数 `N` | 总对数 | S1 耗时 (s) | S2 耗时 (s) | S3 推演 (s) | S3 哈希 (s) | S3 命中步 | S4 耗时 (s) | 总粗筛 (s) | 峰值 RSS (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 31,125 | 0.0004 | 0.0053 | 0.390 | 1.687 | 17,483 | 0.0047 | 2.135 | 494.3 |
| 500 | 124,750 | 0.0009 | 0.0192 | 0.814 | 3.708 | 73,541 | 0.0077 | 4.736 | 494.3 |
| 750 | 280,875 | 0.0015 | 0.0389 | 1.196 | 6.364 | 160,366 | 0.0178 | 8.026 | 494.3 |
| 1,000 | 499,500 | 0.0019 | 0.0701 | 1.621 | 9.147 | 258,846 | 0.0361 | 11.594 | 494.3 |
| 1,410 | 993,345 | 0.0044 | 0.1444 | 2.379 | 14.191 | 518,471 | 0.0769 | 18.971 | 617.3 |

### 6.3 30,000 目标粗筛耗时与瓶颈评估（24 h, `Δt = 20 s`）

在对 `N = 250..1,410` 的实测拟合中，若直接用单幂律外推，容易因小规模下 $O(N)$ 固定开销占主导而低估二次项。改用更符合物理渐近行为的**两项拟合** $t_{\text{hash}}(N) = 0.006398 N + 2.631 \times 10^{-6} N^2$（5 个实测点残差均在 `±0.15 s` 内）：

| 阶段 | 单核幂律外推 (乐观下界) | **两项渐近估计 (推荐参考)** | 主要复杂度 / 瓶颈说明 |
|---|---:|---:|---|
| Stage 1 近远地点筛 | 0.2 s | **~2.0 s** | $O(N \log N + K_1)$，极快 |
| Stage 2 Hoots 几何筛 | 44.9 s | **~65.4 s** (~1.1 min) | $O(K_1)$，估计输入 ~1.15 亿对、输出 ~8,079 万对 |
| Stage 3 SGP4 推演 | 55.7 s | **~50.6 s** (~0.8 min) | $O(N \cdot T)$，C 内核向量化极快 |
| Stage 3 空间哈希 | 611.6 s | **~2,560 s** (~42.7 min) | **占比 ~94%！**纯 Python `dict` + 邻格双层循环 + `set` 查表 |
| Stage 4 Smart Sieve | 9.2 s | **~34.8 s** (~0.6 min) | NumPy 向量化 |
| **粗筛合计（单核当前代码）** | **~12–14 min** | **~45 min（区间 30–60 min）** | 相比理论暴力 $1.94 \times 10^{12}$ 对步，检查量减少 **~1,327×** |

> **关键内存与密度提示**：
> 1. 当前实现将 Stage 2 幸存对放入 Python `set[int]`（`allowed_key_set`）。在 3 万目标下约 **8,079 万对**，仅该集合就需约 **~6 GB 内存**；且 24 h 累计命中快照约 `2.35 亿` 步，若全量保存在内存会爆 OOM。
> 2. 真实 3 万目标目录通常包含大量碎块（散布更宽）和巨型星座（如 Starlink 在 540–560 km 高度壳层高度聚集），实际局部耗时可能随壳层密度向上波动。
> 3. **若落实第 7 节扩展优化**（C++/Rust/Cython 网格哈希消除 Python 循环，加速 10–30×，配合 8–16 核多进程 + 流式分块），**3 万目标 24 h 粗筛耗时可压缩至约 30–70 秒**。

---

## 7. 后续扩展建议

在主流程已稳定实现 Stage 0–5 的基础上，面向**更高精度验证**与**3 万目标生产级吞吐量**，推荐以下三项扩展：

### 7.1 三次 Hermite 样条 / Chebyshev 轨道插值（Coarse-to-Fine 降采样）
- **核心思路**：把 SGP4 推演步长从 `20 s` 放宽至 `120–300 s`，利用每个采样点自带的位置和速度 $(\mathbf{r}_k, \mathbf{v}_k)$ 构造分段三次 Hermite 多项式（或 Chebyshev 级数）连续逼近轨道，再在多项式上解析/半解析求两星距离极小区间。
- **预期收益**：在 3 万颗 + 7 天长预报窗口下可减少 **5–15×** 的 SGP4 推演次数；对单核内存带宽也有显著缓解。
- **实施注意点**：需对高偏心率 HEO 近地点（曲率变化快）使用自适应分段步长，并在插值误差上叠加安全余量。

### 7.2 `scipy.spatial.cKDTree` 作为空间哈希的零漏检交叉验证器
- **核心思路**：保持主流程均匀空间哈希网格（固定阈值查询 $O(1)$、原理透明），在测试/基准脚本中并行引入 `cKDTree(r_step).query_pairs(r=cell_size_km)`（C 实现、免调网格边长）。
- **预期收益**：可作为**独立算法基准**交叉验证哈希键打包、边界取整与 13 邻域偏移是否零漏检，同时定量对比“均匀空间哈希 vs KD-Tree”在不同轨道密度分布下的耗时。

### 7.3 面向 3 万目标的时间分块流式处理、高度壳层分桶与多进程并行
- **时间分块流式（Time-Chunked Streaming）**：将 24 h / 7 d 窗口切分为 15–30 min 独立时间片，每片推演 → 哈希 → Smart Sieve 立即产出紧凑候选窗并释放原始 `r, v` 快照，将峰值内存稳定控制在数百 MB 内。
- **去除全量 Python `allowed_key_set`**：改为对 Stage 2 候选对按卫星分桶存成压缩 CSR 邻接表，或仅在做 Stage 4 之前直接进行 Stage 2 几何筛 / 使用位图索引，彻底消除 ~6 GB 的 Python `set` 内存开销。
- **高度壳层分桶 + 多进程/原生扩展**：按高度带（如 400–650 km 密集壳层、650–1,200 km、MEO、GEO）切分任务并行调度到多核 CPU；把 Stage 3 内层网格桶构建与邻格检查下沉到 Cython / Numba / Rust / C++，可将 3 万目标粗筛从 ~45 min 降至 **分钟级甚至 1 分钟内**。

---

## 8. 目录结构

```text
conjunction_screening/
├── pyproject.toml                  # 依赖声明与 pytest 配置
├── README.md                       # 本说明文档
├── data/                           # orekit-data.zip 与下载缓存的 TLE（.gitignore 忽略）
├── outputs/                        # screening_report.json / screening_events.csv / benchmark_scaling.json
├── src/conjunction/
│   ├── config.py                   # 物理常数、ScreeningConfig 与 CovarianceModelConfig
│   ├── tle_loader.py               # Stage 0：下载/缓存、校验和、120h 超龄过滤、分层抽样
│   ├── filters/
│   │   ├── apogee_perigee.py       # Stage 1：排序扫描线近远地点高度筛
│   │   ├── hoots_geometry.py       # Stage 2：Hoots 交线几何筛（含近共面/HEO 放行与 J2 裕量）
│   │   ├── spatial_grid.py         # Stage 3：动态边长三维均匀空间哈希网格
│   │   └── smart_sieve.py          # Stage 4：Smart Sieve 保守下界剪枝与窗口合并
│   ├── probability.py              # RTN 协方差、B 平面投影、数值积分与 NASA 稀释区/风险分级
│   ├── orekit_engine.py            # Stage 5：Orekit 13.1 TCA 优化与 Alfano2005 / Alfriend1999Max
│   ├── pipeline.py                 # 全流程串联、控制台汇总表与 JSON/CSV 导出
│   └── cli.py                      # 命令行入口（All-vs-All / One-vs-All）
├── scripts/
│   └── benchmark_scaling.py        # 步长对比与多规模 30,000 目标耗时外推脚本
└── tests/
    ├── test_config.py
    ├── test_tle_loader.py
    ├── test_filters.py             # 含 2s 密集暴力真值防漏检测试
    ├── test_probability.py         # Orekit 与纯 Python 公式交叉验证 + NASA 分级测试
    ├── test_orekit_refinement.py   # 合成极轨交会 TCA 精度 + 低相对速度防护测试
    └── test_pipeline.py            # One-vs-All 一致性与报告导出测试
```
