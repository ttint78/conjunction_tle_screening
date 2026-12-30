# TLE 卫星碰撞预警粗筛与 Orekit 精算系统设计文档

- **日期**：2026-12-29
- **状态**：已批准（含历元年龄 ≤ 120 小时过滤与流程图要求）
- **目标定位**：教学与工程原型（All-vs-All 编目级自筛为核心，兼顾 One-vs-All 子集接口）

---

## 1. 背景、意图与目标

### 意图
构建一个结构清晰、注释详尽的 Python + Orekit 卫星碰撞预警原型程序：仅使用公开 TLE 数据，通过多级几何与时空粗筛快速剔除不可能交会的卫星对，再将少量候选对送入 Orekit 精算最近接近时刻（TCA）、最小交会距离以及碰撞概率（$P_c$ 与 $P_{c,\max}$），并配套系统性的 `README.md` 学习文档、约 1000 颗真实卫星的 TLE 验证结果与 3 万颗目标粗筛耗时评估。

### 目标（Goals）
1. **以 All-vs-All 为核心**，支持对整个输入 TLE 目录进行任意两两卫星碰撞筛查；同时提供可选的 `--primary` 参数支持指定主星的 One-vs-All 子集筛查。
2. **四级串联粗筛漏斗**（每级解耦成独立模块，支持通过 CLI 开关或参数观察逐级过滤率与耗时）：
   - Stage 0：TLE 解析与有效性预过滤（剔除格式错误、偏心率 $\ge 1$、近地点过低/已衰减或 SGP4 初始化报错目标并记录统计）。
   - Stage 1：**近远地点高度筛（Apogee-Perigee Filter）**。
   - Stage 2：**Hoots 轨道交线几何筛（Geometric / Line-of-Nodes Filter）**。
   - Stage 3：**三维时空网格索引（Uniform Spatial Hash Grid）**（基于 `sgp4` 批量向量化推演）。
   - Stage 4：**Smart Sieve 局部保守剪枝与事件窗合并**（Alfano 思路）。
3. **Orekit 精算阶段**（`orekit-jpype` 调用本机 OpenJDK 21）：
   - 使用 `TLEPropagator` 在候选时间窗内通过一维连续优化求精确 TCA 与最小距离。
   - 构建惯性系/遭遇平面（B-plane）并转换经验 RTN 协方差。
   - 计算 **Foster 2D 碰撞概率（$P_c$）** 与 **最大碰撞概率上界（$P_{c,\max}$，Alfriend 1999 / Alfano 思路）**。
4. **中文详尽注释与 `README.md`**：阐明算法流程、数学公式、坐标系（TEME / EME2000 / RTN / B-plane）、TLE 无协方差局限性、实测结果、3 万颗粗筛耗时分析，以及后续扩展建议（`cKDTree` 零漏检验证、Hermite/Chebyshev 插值、时间分块流式与壳层分桶/多进程并行）。
5. **实测验证与规模评估**：从 CelesTrak 自动下载并缓存约 1000 颗最新卫星 TLE 进行端到端验证，并通过多规模基准测试 + 理论复杂度分析给出 3 万颗目标粗筛耗时估算。

### 非目标（Non-Goals）
- 不构建 Web 前端、数据库、消息队列或实时定时任务。
- 不追求业务级 CDM 精度（不拉取 Space-Track SP 精密星历、真实协方差或大气阻力实测参数）。
- 本阶段**不**在主流程代码中实现 Hermite/Chebyshev 插值、`cKDTree` 替代实现或 3 万颗流式分块多进程架构（三者作为“后续扩展建议”写入 `README.md`）。

### 反目标（Anti-Goals）
- 为了追求速度随意压缩安全余量，导致真实近距交会被漏检。
- 把 TLE + 经验协方差算出的 $P_c$ 包装为真实运行级碰撞概率（必须在输出和文档中显式标注假设前提）。
- 粗筛全靠 Python 逐星逐点调用 JVM，使性能严重失真且失去双引擎分层演示价值。

---

## 2. 约束与环境现状

- **运行环境**：Linux, Python 3.12.16, OpenJDK 21, `uv` 可用；当前目录为空仓库，尚未安装 `orekit-jpype` / `sgp4` / `numpy` / `scipy`。
- **外部数据源**：已验证 `https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle` 可直连返回 HTTP 200（免登录）。
- **TLE 固有局限**：TLE 不含误差协方差矩阵与精确目标尺寸，且 SGP4 为解析/半解析平均根数模型，存在随历元年龄增长的预报误差；因此所有几何粗筛均需包含安全余量，且 $P_c$ 必须依赖显式配置的经验 RTN 协方差和硬球组合半径。

---

## 3. 架构方案对比（Approaches）

| 方案 | 描述 | 取舍 | 结论 |
|---|---|---|---|
| **方案 A：双引擎多层漏斗（`sgp4` 粗筛 + Orekit 精算）** | Stage 0–4 用 `sgp4` (`SatrecArray`) + NumPy 批量完成；仅幸存候选对进入 `orekit-jpype` 精算 TCA 与 $P_c / P_{c,\max}$。 | 多引入轻量包 `sgp4`，需在文档中说明粗筛 TEME 与精算参考系微差（米级）；但吞吐量高、分层符合真实 SSA 工程实践。 | **用户已选定** |
| **方案 B：全流程纯 Orekit** | 粗筛采样与精算全部通过 `orekit-jpype` 调用 JVM。 | 零双传播器差异，但 Python ↔ JVM 百万级循环调用开销大，外推 3 万颗严重失真。 | 未选用 |
| **方案 C：高度筛 + Smart Sieve（无网格）+ Orekit** | 去掉三维空间哈希网格。 | 代码更少，但密集 LEO 壳层（如 540–560 km）下难以抑制 $O(M^2)$ 候选对爆炸。 | 未选用 |

**附加决策（用户明确指定）**：
- 将 **Hoots 轨道交线几何筛（Geometric / Line-of-Nodes Filter）** 加入方案 A 并在工程代码中实现。
- 将 **`cKDTree` 零漏检对照验证**、**三次 Hermite/Chebyshev 轨道插值**、**时间分块流式处理与壳层分桶/多进程** 写入 `README.md` 的“后续扩展建议”章节，不在主流程实现。

---

## 4. 详细设计

### 4.1 整体数据流

```text
CelesTrak TLE (缓存于 data/)
        │
        ▼
[Stage 0] TLE 解析与有效性预过滤 (sgp4.api.Satrec)
        │  有效卫星列表 (N 颗)
        ▼
[Stage 1] Apogee-Perigee 高度包络筛 (排序扫描线 / 区间重叠)
        │  径向可重叠候选对
        ▼
[Stage 2] Hoots 轨道交线几何筛 (Line-of-Nodes 解析最小径向差 + 近共面回退)
        │  几何可交会活跃对 + 参与后续推演的活跃卫星索引
        ▼
[Stage 3] 三维时空网格索引 (sgp4 SatrecArray 批量推演 + 26 邻域空间哈希)
        │  各时间步近距网格命中对 (i, j, t_k)
        ▼
[Stage 4] Smart Sieve 保守剪枝 + 邻近时间步合并
        │  去重后的候选交会事件 [(i, j, t_start, t_end, coarse_dmin)]
        ▼
[Stage 5] Orekit 精算引擎 (orekit-jpype)
   ├─ TLEPropagator 连续优化求解精确 TCA、d_min、相对位置/速度
   ├─ 经验 RTN 协方差构建与惯性系/B 平面投影
   └─ Foster 2D P_c 与 Alfriend/Alfano P_c,max
        │
        ▼
输出：控制台汇总表格 + JSON/CSV 结果报告 + 各阶段漏斗统计与耗时
```

### 4.2 模块划分（由实施者可微调内部命名，保持职责清晰）

```text
conjunction_screening/
├── pyproject.toml                  # 依赖声明 (orekit-jpype, sgp4, numpy, scipy, requests)
├── README.md                       # 完整流程思路、公式推导、实测报告、3万颗耗时估算、后续扩展建议
├── data/                           # 缓存下载的 TLE 文件（.gitignore 忽略大文件或保留说明）
├── outputs/                        # 运行生成的 JSON / CSV 报告与基准测试结果
├── src/
│   └── conjunction/
│       ├── __init__.py
│       ├── config.py               # 筛选参数、物理常数、经验协方差模型配置（dataclass）
│       ├── tle_loader.py           # CelesTrak 下载/缓存、3 行 TLE 解析、Stage 0 有效性过滤
│       ├── filters/
│       │   ├── __init__.py
│       │   ├── apogee_perigee.py   # Stage 1: 近远地点高度包络筛（排序扫描线）
│       │   ├── hoots_geometry.py   # Stage 2: Hoots 轨道面交线几何筛（含近共面与 J2 余量）
│       │   ├── spatial_grid.py     # Stage 3: 三维均匀空间哈希网格（含安全边长推导）
│       │   └── smart_sieve.py      # Stage 4: Smart Sieve 保守剪枝与时间窗合并
│       ├── orekit_engine.py        # Orekit JVM 初始化、orekit-data 配置、TCA 连续优化、Pc/Pc_max 计算
│       ├── probability.py          # 经验 RTN 协方差模型、B-plane 投影与 Foster 2D / Alfriend Pc_max 解析对照
│       ├── pipeline.py             # 串联 Stage 0–5，统计每级输入/输出对数、过滤率与耗时
│       └── cli.py                  # 命令行入口（支持 All-vs-All 与 --primary One-vs-All）
├── scripts/
│   └── benchmark_scaling.py        # 多规模基准测试 + 30,000 目标粗筛耗时外推脚本
└── tests/
    ├── test_filters.py             # 单元测试：高度筛、Hoots 交线筛、网格索引、Smart Sieve（防漏检）
    ├── test_orekit_refinement.py   # 单元测试：合成双星已知交会时刻与距离验证 TCA 精度
    └── test_probability.py         # 单元测试：Foster 2D Pc 与 Pc_max 数值一致性（自研 vs Orekit）
```

### 4.3 关键算法与默认参数（标明“我的建议”，可在实施前/CLI 调整）

1. **默认筛查参数（我的建议）**：
   - 预报窗口 `duration_hours = 24.0`
   - 距离阈值 `miss_distance_km = 10.0`
   - 组合硬球半径 `combined_radius_m = 20.0`
   - 粗筛步长 `step_seconds = 60.0`
   - 起始时刻：默认当前 UTC 时刻（或支持 CLI 传入 ISO8601 字符串以保证可复现性）。
   - **安全余量策略**：
     - **Stage 0 有效性阈值（含用户追加要求）**：剔除格式/校验和错误、偏心率 $e \ge 0.99$（避免抛物/双曲线及极端退化）、近地点高度 $< 120\text{ km}$（已再入/即将再入）、**历元时间与参考/当前时间差大于 `120` 小时（`|epoch - reference_time| > max_tle_age_hours`，默认 `120.0`）**以及 SGP4 初始化报错目标，并在日志和输出报告中明确注明各类剔除数量及超龄 TLE 摘要。
     - **全轨道区域兼容与零漏检余量（Builder Check 后明确）**：代码不假设仅限于 LEO，而是兼容 **LEO/MEO/GEO/HEO 全轨道域**；在验证时从 CelesTrak `GROUP=active` 按轨道高度带分层抽样约 1000 颗（或同时支持用户传入任意完整/指定 TLE 文件）。
     - Apogee-Perigee 径向余量：`ap_margin_km` 默认取 `miss_distance_km + 25.0`（覆盖 SGP4 短周期摄动、$J_2$ 及预报期大气阻力衰减引起的近/远地点半径波动，且对高偏心/高龄 TLE 按经验公式自适应增加；具体公式在代码注释与 README 中写明）。
     - Hoots 轨道面交线筛：仅在两轨道相对倾角 $I_{rel}$ 大于近共面阈值（如 `0.5°`）且两者均为低/中偏心率椭圆（如 $e < 0.7$）时启用严格交线径向差过滤；并考虑预报期内 $J_2$ 升交点进动 $\Delta\Omega$ 及近地点幅角漂移 $\Delta\omega$ 导致的交点径向变化余量；对于近共面（$I_{rel} \le 0.5^\circ$）或高偏心/深空 SDP4 特殊轨道（$e \ge 0.7$）直接放行进入时空网格（宁可多留，绝不漏检）。
     - **三维时空网格单元边长（动态速度上界，Builder Check 后明确）**：网格边长在每个粗时间步（或全局）按活跃目标实际最大速度动态推导：$L_{cell} = d_{thresh} + v_{rel,\max} \cdot (\Delta t / 2) + \text{margin}$，其中 $v_{rel,\max} = 2 \cdot \max_i \|\mathbf{v}_i\|$（自动覆盖 HEO 近地点 $>18\text{ km/s}$ 的反向交会，不再硬编码 LEO 15.6 km/s）。在粗筛步长上，由于步长越小网格边长越小、选择性越高，默认步长建议 **`10s`–`20s`**（实测 `sgp4` 速度与内存权衡后确定，并在 README 对比 `10s / 20s / 30s / 60s`）。
2. **Stage 4 — Smart Sieve**：
   - 仅评估同时通过 Stage 1、Stage 2 且在 Stage 3 网格相邻 26 格内出现的 `(i, j, t_k)`（先用位掩码或 `uint64` pair key 做快速集合查表，避免重复算未过几何筛的对）。
   - 对每一对计算相对位置 $\mathbf{r}_{rel}$ 与相对速度 $\mathbf{v}_{rel}$：
     - 区间 $[t_k - \Delta t/2, t_k + \Delta t/2]$ 内按匀速线性近似求最近距离 $d_{lin}$ 与相对时刻 $\tau^*$（钳制在半步长内）。
     - 扣除二体引力差加速度余量（保守上界 $a_{rel,\max} \cdot (\Delta t/2)^2 / 2$，其中 $a_{rel,\max}$ 由两星当前地心距计算 $\mu/r_1^2 + \mu/r_2^2$ 的局部保守界），得到保守距离下界 $d_{lb}$。
     - 若 $d_{lb} \le d_{thresh}$，则标记命中，并将同一 `(i, j)` 在连续/相隔 ≤ 1 步的命中合并为一个候选交会时间窗 `[t_start - step, t_end + step]`（留足裕量供 Orekit 优化）。
     - **长时伴飞/编队窗口保护（Builder Check 后明确）**：若某卫星对连续命中窗过长（例如超过 `20 min`），说明属于编队飞行、对接组合体或共位 GEO，直接标记 `LONG_TERM` 并单独统计，不再展开成海量重复窗口淹没短期交会结果。
3. **Stage 5 — Orekit 精算与概率**：
   - 用 `orekit-jpype` 启动 JVM，配置 `orekit-data`（具体获取/初始化方式在实现时核实 `orekit-jpype` 与 `orekitdata` 的最新兼容写法）。
   - 对每个候选交会窗 `[t_start, t_end]`：
     - 统一在 **EME2000** 惯性系下调用两颗卫星的 `TLEPropagator.getPVCoordinates(date, eme2000)` 构造距离函数 $d(t)$。
     - 先在窗内做密集采样定位局部极小区间（防止多峰或窗边缘截断），再用 `scipy.optimize.minimize_scalar(..., method='bounded')`（Brent 算法）精确求解 `TCA` 与 `d_min`（时间收敛容差如 `1e-4 s`）。
     - **非短期交会防护（Builder Check 后明确）**：若精算时刻 `v_rel < 0.1 km/s`（可配置）或 Stage 4 已标记 `LONG_TERM`，则标注为 `NON_SHORT_TERM`（编队/伴飞/对接/GEO 共位），跳过 B 平面投影与 Foster 2D / `Alfriend1999Max` 计算（`Pc = None`, `Pc_max = None`），避免法向量病态与短期交会公式失效；控制台 Top 交会表默认优先展示**短期交会事件**并单列非短期事件计数（JSON/CSV 报告中保留全部记录及 `encounter_type` 标签）。
     - **经验 RTN 协方差模型（我的建议）**：按卫星历元年龄 + 传播时间 $\Delta t_{age}$（小时）设置对角 RTN 标准差（单位：m），例如默认基线：
       - $\sigma_R = 100 + 2.0 \times \Delta t_{age}$
       - $\sigma_T = 500 + 30.0 \times \Delta t_{age}$
       - $\sigma_N = 100 + 2.0 \times \Delta t_{age}$
       （均为显式可配置参数，文档中说明典型 LEO TLE 误差呈切向主导、随历元年龄增长的特征，但不代表真实个体误差。）
     - 将两星各自 RTN 协方差旋转至 EME2000 并相加得相对位置协方差 $P_{rel}$（假设两星误差统计独立），再投影到以相对速度 $\mathbf{v}_{rel}$ 为法向的 **2D 遭遇平面（B-plane）** 得 $2\times 2$ 协方差矩阵 $C_B$ 和 miss 矢量 $\mathbf{b}$。
     - **概率计算**：核实所安装 Orekit 版本中 `org.orekit.ssa.collision.shorttermencounter.probability.twod` 下的 `Foster1992` / `Alfriend1999Max` 类签名并优先调用；同时在 `probability.py` 中保留清晰的数学实现供单元测试交叉验证及教学对照（保证两者相对误差可解释）。
4. **3 万颗目标粗筛耗时评估方案（Builder Check 后明确）**：
   - CelesTrak `GROUP=active` 本身已有超过 10,000 颗真实在轨卫星，因此 `scripts/benchmark_scaling.py` 优先使用**真实 CelesTrak 目录子集**（例如 `N = 500, 1000, 2000, 4000, 8000`）实测各阶段耗时、候选对数与峰值内存，避免单纯克隆 1,000 颗带来的密度失真。
   - 若需额外演示“高密度星座壳层”极端场景，单独增设一组对比测试并明确区分“真实活跃目录外推”与“高密壳层压力场景”的 30,000 目标估算区间，同时给出与理论全对全 $O(N^2 \cdot T)$ 暴力的加速比。

### 4.4 留给实施者决定的细节
- `orekit-jpype`、`orekitdata` 的确切安装方式与版本号（依赖当前 PyPI 可用版本）。
- Orekit 内置 `Foster1992` / `Alfriend1999Max` 等 API 的准确类名与调用签名（安装后核查）。
- 粗筛默认时间步长（如 `10s` / `15s` / `20s`）和网格边长在实测速度与漏检率之间的最终微调（但必须满足零漏检安全余量原则）。
- 输出表格格式化细节（`rich` 或标准库格式化）以及 CSV/JSON 字段命名。
- 经验 RTN 协方差默认系数（保持可通过 CLI/配置轻松覆盖）。

---

## 5. 验证策略

1. **真实数据端到端验证**：从 CelesTrak `GROUP=active` 拉取最新活跃卫星目录并分层抽样约 1000 颗（覆盖 LEO 密集壳层及 MEO/GEO/HEO），运行完整 All-vs-All 流程并检查：
   - 无异常崩溃，所有阶段耗时与漏斗过滤率清晰打印。
   - 短期交会 Top 事件（按 `d_min` 排序）的 TCA、相对速度、RTN 位置差、$P_c$ 与 $P_{c,\max}$ 物理量级合理（如 LEO 迎面相对速度约 10–15 km/s，且 $0 \le P_c \le P_{c,\max} \le 1$）；非短期伴飞/对接/GEO 共位目标单独标记 `NON_SHORT_TERM` 并计数，不污染短期 Top 榜。
2. **核心过滤器防漏检单元测试**：构造若干人工/小样本集合（如 50–100 颗），与暴力全对全（逐对、密集步长）对比，验证 Stage 1–4 不会漏掉阈值内的真实交会（特别是近共面、高偏心、跨格边界、反向高速交会等边界情况）。
3. **精算与概率单元测试**：
   - 构造两颗在已知时刻 $t^*$ 精确交叉（如垂直极轨在北极点相交）的合成卫星对，验证 Orekit 精算得到的 TCA 与 $d_{min}$ 误差满足预期。
   - 对已知 $C_B$、$\mathbf{b}$ 和硬球半径 $R$ 的算例，交叉验证 `probability.py` 的解析/数值结果与 Orekit `twod` 类一致（并验证解析上界 $P_c \le P_{c,\max}$）。
4. **One-vs-All 子集回归**：测试 `--primary <NORAD_ID>` 模式的结果与 All-vs-All 中包含该主星的结果严格一致。

---

## 6. `README.md` 必含内容清单

1. 项目简介与运行环境安装说明（`uv`/Python 3.12/OpenJDK 21/`orekit-jpype`/`orekit-data`）。
2. 完整流程图（使用 **Mermaid 流程图**直观展示 Stage 0 → Stage 5 的工程流程与过滤分支）与逐级漏斗思路，解释每级为什么能过滤、复杂度变化及安全余量推导。
3. 核心数学与坐标转换讲解：Apogee-Perigee、Hoots 交线公式与近共面退化、三维空间哈希与 26 邻域、Smart Sieve 相对运动下界、TEME vs EME2000 vs RTN vs B-plane、Foster 2D $P_c$ 与 $P_{c,\max}$。
4. TLE 无协方差局限性与经验协方差假设说明（明确免责声明）。
5. 约 1000 颗真实卫星验证结果（各阶段耗时、过滤率表、Top 交会样例）。
6. **3 万颗目标粗筛耗时评估**（实测多规模基准表 + 外推模型 + 内存占用与瓶颈分析）。
7. **后续扩展建议**（专门一节详细说明）：
   - 三次 Hermite 样条 / Chebyshev 轨道插值（Coarse-to-Fine 降采样）
   - `cKDTree` 空间索引与均匀网格的零漏检交叉验证对比
   - 面向 3 万颗规模的时间分块流式处理、高度壳层分桶与多进程并行优化
