"""全局物理常数与筛选配置定义。

本模块集中管理所有可调参数与物理常数，确保粗筛（Stage 0–4）与
Orekit 精算（Stage 5）共享同一套参数口径，并便于通过 CLI 覆盖。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ==============================================================================
# 地球动力学基础常数（WGS-84 / EGM96 常用标准值）
# ==============================================================================
EARTH_RADIUS_KM: float = 6378.137          # 地球赤道半径 [km]
MU_KM3_S2: float = 398600.4418             # 地球引力常数 GM [km^3/s^2]
J2: float = 1.08262668e-3                  # 地球扁率带谐系数 J2 [无量纲]
SECONDS_PER_DAY: float = 86400.0
TWO_PI: float = 2.0 * 3.141592653589793


@dataclass(frozen=True)
class CovarianceModelConfig:
    """TLE 经验位置误差协方差模型（RTN 坐标系，单位：m）。

    重要说明：
    TLE 本身不包含协方差矩阵。为演示短期交会碰撞概率（Pc）的计算流程，
    此处采用常见的经验对角 RTN 模型：
        sigma_k(age_h) = base_k + rate_k * |age_h|
    其中 age_h = (TCA - TLE_epoch) 的小时数。LEO 典型特征是沿迹（T）误差
    远大于径向（R）与法向（N），且随历元年龄近似线性增长。
    该结果仅作教学与趋势参考，不等同于 Space-Track CDM 中的真实协方差。
    """

    sigma_r_base_m: float = 100.0
    sigma_r_rate_m_per_h: float = 2.0
    sigma_t_base_m: float = 500.0
    sigma_t_rate_m_per_h: float = 30.0
    sigma_n_base_m: float = 100.0
    sigma_n_rate_m_per_h: float = 2.0
    max_sigma_m: float = 50_000.0  # 防止极端输入造成数值溢出


@dataclass
class ScreeningConfig:
    """多级碰撞预警筛查全流程配置。"""

    # ---------- 预报窗口与阈值 ----------
    duration_hours: float = 24.0             # 预报窗口总时长 [h]
    step_seconds: float = 20.0               # Stage 3 粗筛采样步长 [s]（平衡网格边长与推演次数）
    miss_distance_km: float = 10.0           # 筛查最小距离阈值 [km]
    combined_radius_m: float = 20.0          # 两目标组合硬球半径 R = r1 + r2 [m]

    # ---------- Stage 0: TLE 有效性预过滤 ----------
    max_eccentricity: float = 0.99           # 剔除 e >= 0.99 的抛物/双曲线或极端退化轨道
    min_perigee_alt_km: float = 120.0        # 剔除近地点高度 < 120 km 的已再入/将再入目标
    max_tle_age_hours: float = 120.0         # 剔除 |epoch - reference_time| > 120 h 的过期/异常 TLE

    # ---------- Stage 1: Apogee-Perigee 高度包络筛 ----------
    ap_extra_margin_km: float = 25.0         # 除 miss_distance_km 外附加的径向摄动余量 [km]
    ap_eccentricity_margin_scale: float = 50.0  # 对偏心轨道额外叠加 e * scale [km] 的安全余量
    ap_age_margin_km_per_day: float = 2.0    # 随 TLE 历元年龄（天）附加的阻力衰减/误差余量 [km/day]

    # ---------- Stage 2: Hoots 轨道交线几何筛 ----------
    enable_hoots: bool = True
    hoots_coplanar_deg: float = 0.5          # 相对倾角 <= 0.5° 视为近共面，直接放行以防奇异与漏检
    hoots_max_eccentricity: float = 0.7      # 偏心率 >= 0.7（HEO/SDP4 强摄动）直接放行
    hoots_extra_margin_km: float = 20.0      # 交线处径向差的额外安全余量 [km]（覆盖短周期与 SGP4 误差）

    # ---------- Stage 3: 三维均匀空间哈希网格 ----------
    grid_extra_margin_km: float = 5.0        # 网格边长附加余量 [km]，防止浮点舍入边界漏检

    # ---------- Stage 4: Smart Sieve 保守剪枝 ----------
    enable_smart_sieve: bool = True
    sieve_extra_margin_km: float = 1.0       # Smart Sieve 下界额外安全余量 [km]
    max_merge_gap_steps: int = 1             # 相邻 <= 1 个步长的命中合并为同一交会窗
    window_padding_steps: int = 1            # 输出窗口前后各扩展的步长数，给 Orekit 优化留裕量
    max_short_term_window_s: float = 1200.0  # 连续命中窗超过 20 min 视为 LONG_TERM（伴飞/对接/GEO 共位）

    # ---------- Stage 5: Orekit 精算与短期交会防护 ----------
    min_short_term_vrel_km_s: float = 0.1    # TCA 相对速度 < 0.1 km/s 标记为 NON_SHORT_TERM，跳过 B 平面 Pc
    refine_scan_samples: int = 25            # 候选窗内 Brent 优化前的粗扫采样点数
    refine_time_tol_s: float = 1e-4          # Brent 优化时间收敛容差 [s]
    covariance: CovarianceModelConfig = field(default_factory=CovarianceModelConfig)

    def validate(self) -> None:
        """校验配置参数合法性，尽早暴露非法输入。"""
        if self.duration_hours <= 0:
            raise ValueError("duration_hours 必须大于 0")
        if self.step_seconds <= 0:
            raise ValueError("step_seconds 必须大于 0")
        if self.miss_distance_km <= 0:
            raise ValueError("miss_distance_km 必须大于 0")
        if self.combined_radius_m <= 0:
            raise ValueError("combined_radius_m 必须大于 0")
        if self.max_tle_age_hours <= 0:
            raise ValueError("max_tle_age_hours 必须大于 0")
        if not (0.0 < self.max_eccentricity < 1.0):
            raise ValueError("max_eccentricity 必须在 (0, 1) 内")
