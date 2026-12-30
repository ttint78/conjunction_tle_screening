"""Stage 5：Orekit 精算引擎（TCA 连续优化 + 2D 碰撞概率）。

利用 ``orekit-jpype`` 驱动 Java 侧 Orekit 13.x：
1. 为候选窗口涉及的卫星构建 ``TLEPropagator``，统一在 **EME2000** 惯性系下计算状态向量；
2. 在粗筛候选时间窗 [t_start, t_end] 内先做密集采样定位局部极小区间，
   再使用 ``scipy.optimize.minimize_scalar(..., method='bounded')``（Brent 法）
   求解亚毫秒级精度的最近接近时刻（TCA）与最小距离 d_min；
3. 计算主星 RTN 坐标系下的相对位置分量 (ΔR, ΔT, ΔN) 供物理直观诊断；
4. 若为短期交会（not long_term 且 v_rel >= min_short_term_vrel_km_s）：
   - 将两星各自基于 (TCA - epoch) 年龄计算的经验 RTN 协方差旋至 EME2000 并相加；
   - 投影到 2D B 平面并化至主轴坐标系；
   - 调用 Orekit 内置 ``Alfano2005`` 与 ``Alfriend1999Max`` 计算 Pc 与 Pc_max，
     并同时保存极坐标数值积分对照值（pc_numeric_check）。
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import jpype
import numpy as np
from scipy.optimize import minimize_scalar

from .config import ScreeningConfig
from .filters.smart_sieve import CandidateWindow
from .probability import (
    alfriend_1999_max_pc_analytic,
    classify_nasa_risk_level,
    empirical_rtn_covariance_m2,
    foster_2d_pc_numeric,
    is_in_dilution_region,
    project_to_b_plane,
    rtn_to_eci_matrix,
    to_principal_b_plane,
)
from .tle_loader import SatelliteRecord

logger = logging.getLogger(__name__)

_OREKIT_INITIALIZED = False
_DEFAULT_DATA_ZIP = Path(__file__).resolve().parents[2] / "data" / "orekit-data.zip"


@dataclass
class ConjunctionEvent:
    """Orekit 精算后的单个交会事件结果。"""

    primary_norad: int
    primary_name: str
    secondary_norad: int
    secondary_name: str
    primary_regime: str
    secondary_regime: str
    tca_utc: str
    tca_offset_s: float
    miss_distance_km: float
    miss_distance_m: float
    relative_speed_km_s: float
    rtn_r_m: float                       # 主星 RTN 径向位置差 [m]
    rtn_t_m: float                       # 主星 RTN 沿迹位置差 [m]
    rtn_n_m: float                       # 主星 RTN 法向位置差 [m]
    encounter_type: str                  # SHORT_TERM 或 NON_SHORT_TERM
    window_duration_s: float
    coarse_dmin_km: float
    b_miss_m: Optional[float]            # B 平面内 miss 距离（应近似等于 d_min）
    sigma_x_m: Optional[float]           # B 平面协方差主轴短轴标准差 [m]
    sigma_y_m: Optional[float]           # B 平面协方差主轴长轴标准差 [m]
    mahalanobis_dist: Optional[float]    # 马氏距离 d_M
    in_dilution_region: Optional[bool]   # NASA Appendix M: d_M < sqrt(2) 概率稀释区标记
    hbr_exceeds_4sigmax: Optional[bool]  # NASA Appendix N: R > 4*sigma_x 数值积分提示
    nasa_risk_level: str                 # HIGH / DILUTION_WATCH / MEDIUM / LOW / NON_SHORT_TERM
    pc_alfano_2005: Optional[float]      # Orekit Alfano2005 计算的 2D 碰撞概率 Pc
    pc_max_alfriend_1999: Optional[float]  # Orekit Alfriend1999Max 最大碰撞概率上界（小圆盘超界时钳制到 1.0）
    pc_numeric_check: Optional[float]    # 纯 Python 数值积分对照值
    pc_max_analytic_check: Optional[float]  # 纯 Python 解析上界对照值
    combined_radius_m: float
    primary_age_at_tca_h: float
    secondary_age_at_tca_h: float
    within_threshold: bool               # 精算 d_min <= miss_distance_km

    def to_dict(self) -> dict:
        return {
            "primary_norad": self.primary_norad,
            "primary_name": self.primary_name,
            "secondary_norad": self.secondary_norad,
            "secondary_name": self.secondary_name,
            "primary_regime": self.primary_regime,
            "secondary_regime": self.secondary_regime,
            "tca_utc": self.tca_utc,
            "tca_offset_s": round(self.tca_offset_s, 4),
            "miss_distance_km": round(self.miss_distance_km, 6),
            "miss_distance_m": round(self.miss_distance_m, 3),
            "relative_speed_km_s": round(self.relative_speed_km_s, 5),
            "rtn_r_m": round(self.rtn_r_m, 3),
            "rtn_t_m": round(self.rtn_t_m, 3),
            "rtn_n_m": round(self.rtn_n_m, 3),
            "encounter_type": self.encounter_type,
            "window_duration_s": round(self.window_duration_s, 2),
            "coarse_dmin_km": round(self.coarse_dmin_km, 6),
            "b_miss_m": round(self.b_miss_m, 3) if self.b_miss_m is not None else None,
            "sigma_x_m": round(self.sigma_x_m, 3) if self.sigma_x_m is not None else None,
            "sigma_y_m": round(self.sigma_y_m, 3) if self.sigma_y_m is not None else None,
            "mahalanobis_dist": round(self.mahalanobis_dist, 5) if self.mahalanobis_dist is not None else None,
            "in_dilution_region": self.in_dilution_region,
            "hbr_exceeds_4sigmax": self.hbr_exceeds_4sigmax,
            "nasa_risk_level": self.nasa_risk_level,
            "pc_alfano_2005": self.pc_alfano_2005,
            "pc_max_alfriend_1999": self.pc_max_alfriend_1999,
            "pc_numeric_check": self.pc_numeric_check,
            "pc_max_analytic_check": self.pc_max_analytic_check,
            "combined_radius_m": self.combined_radius_m,
            "primary_age_at_tca_h": round(self.primary_age_at_tca_h, 3),
            "secondary_age_at_tca_h": round(self.secondary_age_at_tca_h, 3),
            "within_threshold": self.within_threshold,
        }


@dataclass
class RefinementStats:
    """Stage 5 精算统计指标。"""

    input_windows: int
    refined_events: int
    short_term_events: int
    non_short_term_events: int
    within_threshold_short_term: int
    within_threshold_non_short_term: int
    elapsed_s: float

    def to_dict(self) -> dict:
        return {
            "input_windows": self.input_windows,
            "refined_events": self.refined_events,
            "short_term_events": self.short_term_events,
            "non_short_term_events": self.non_short_term_events,
            "within_threshold_short_term": self.within_threshold_short_term,
            "within_threshold_non_short_term": self.within_threshold_non_short_term,
            "elapsed_s": round(self.elapsed_s, 4),
        }


def init_orekit(data_path: Optional[Path] = None) -> None:
    """幂等初始化 Orekit JVM 与基础地球定向/时间尺度数据（orekit-data）。"""
    global _OREKIT_INITIALIZED
    import orekit_jpype as orekit

    if not jpype.isJVMStarted():
        orekit.initVM()

    if _OREKIT_INITIALIZED:
        return

    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler, ZipJarCrawler

    path = Path(data_path) if data_path is not None else _DEFAULT_DATA_ZIP
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 orekit-data: {path}。请先下载 orekit-data.zip 至 data/ 目录。"
        )

    dm = DataContext.getDefault().getDataProvidersManager()
    dm.clearProviders()
    crawler = ZipJarCrawler(File(str(path))) if path.is_file() else DirectoryCrawler(File(str(path)))
    dm.addProvider(crawler)
    _OREKIT_INITIALIZED = True
    logger.info("已初始化 Orekit JVM 并加载数据文件: %s", path)


def _datetime_to_absolutedate(dt_utc: datetime):
    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)
    utc = TimeScalesFactory.getUTC()
    sec = dt_utc.second + dt_utc.microsecond * 1e-6
    return AbsoluteDate(dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour, dt_utc.minute, sec, utc)


def _pv_to_numpy(pv) -> tuple[np.ndarray, np.ndarray]:
    """将 Orekit PVCoordinates（单位 m, m/s）转换为 NumPy 数组。"""
    p = pv.getPosition()
    v = pv.getVelocity()
    r = np.array([p.getX(), p.getY(), p.getZ()], dtype=np.float64)
    vel = np.array([v.getX(), v.getY(), v.getZ()], dtype=np.float64)
    return r, vel


def refine_candidates(
    records: list[SatelliteRecord],
    candidates: list[CandidateWindow],
    reference_time_utc: datetime,
    config: ScreeningConfig,
    orekit_data_path: Optional[Path] = None,
) -> tuple[list[ConjunctionEvent], RefinementStats]:
    """执行 Stage 5：调用 Orekit 精算 TCA、最小距离及 2D 碰撞概率。"""
    t0 = time.perf_counter()
    if not candidates:
        stats = RefinementStats(0, 0, 0, 0, 0, 0, time.perf_counter() - t0)
        return [], stats

    init_orekit(orekit_data_path)

    from org.orekit.frames import FramesFactory
    from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
    from org.orekit.ssa.collision.shorttermencounter.probability.twod import (
        Alfano2005,
        Alfriend1999Max,
    )

    eme2000 = FramesFactory.getEME2000()
    ref_date = _datetime_to_absolutedate(reference_time_utc)
    if reference_time_utc.tzinfo is None:
        ref_dt = reference_time_utc.replace(tzinfo=timezone.utc)
    else:
        ref_dt = reference_time_utc.astimezone(timezone.utc)

    alfano_method = Alfano2005()
    alfriend_max_method = Alfriend1999Max()

    # 惰性缓存仅候选窗口用到的 TLEPropagator，减少无谓 JVM 对象创建
    prop_cache: dict[int, object] = {}

    def _get_propagator(global_idx: int):
        prop = prop_cache.get(global_idx)
        if prop is None:
            rec = records[global_idx]
            tle_obj = TLE(rec.line1, rec.line2)
            prop = TLEPropagator.selectExtrapolator(tle_obj)
            prop_cache[global_idx] = prop
        return prop

    events: list[ConjunctionEvent] = []
    short_term_events = 0
    non_short_term_events = 0
    within_short = 0
    within_non_short = 0

    for cand in candidates:
        p1 = _get_propagator(cand.global_i)
        p2 = _get_propagator(cand.global_j)
        rec1 = records[cand.global_i]
        rec2 = records[cand.global_j]

        def _dist_m(dt_s: float) -> float:
            date = ref_date.shiftedBy(float(dt_s))
            pv1 = p1.getPVCoordinates(date, eme2000)
            pv2 = p2.getPVCoordinates(date, eme2000)
            r1, _ = _pv_to_numpy(pv1)
            r2, _ = _pv_to_numpy(pv2)
            return float(np.linalg.norm(r2 - r1))

        # 1) 窗内粗扫定位局部极小区间（兼顾长窗口防止多峰漏检）
        win_len = max(1e-3, cand.t_end_s - cand.t_start_s)
        n_scan = min(401, max(config.refine_scan_samples, int(math.ceil(win_len / 2.0)) + 1))
        t_grid = np.linspace(cand.t_start_s, cand.t_end_s, n_scan)
        d_grid = np.array([_dist_m(float(t)) for t in t_grid], dtype=np.float64)
        min_idx = int(np.argmin(d_grid))

        # 2) 在极小点邻域 [lo, hi] 内使用 Brent 有界优化求精确 TCA
        lo = float(t_grid[max(0, min_idx - 1)])
        hi = float(t_grid[min(n_scan - 1, min_idx + 1)])
        if hi - lo > config.refine_time_tol_s:
            res = minimize_scalar(
                _dist_m,
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": config.refine_time_tol_s},
            )
            tca_s = float(res.x)
        else:
            tca_s = float(t_grid[min_idx])

        # 3) 在精确 TCA 处提取 EME2000 状态矢量
        tca_date = ref_date.shiftedBy(tca_s)
        pv1 = p1.getPVCoordinates(tca_date, eme2000)
        pv2 = p2.getPVCoordinates(tca_date, eme2000)
        r1_m, v1_ms = _pv_to_numpy(pv1)
        r2_m, v2_ms = _pv_to_numpy(pv2)

        r_rel_m = r2_m - r1_m
        v_rel_ms = v2_ms - v1_ms
        d_min_m = float(np.linalg.norm(r_rel_m))
        d_min_km = d_min_m * 1e-3
        v_rel_km_s = float(np.linalg.norm(v_rel_ms)) * 1e-3

        # 投影相对位置到主星 RTN 坐标系，方便工程直观判读（ΔR/ΔT/ΔN）
        rot1 = rtn_to_eci_matrix(r1_m, v1_ms)
        dr_rtn_m = rot1.T @ r_rel_m

        tca_dt = ref_dt + timedelta(seconds=tca_s)
        age1_h = (tca_dt - rec1.epoch_utc).total_seconds() / 3600.0
        age2_h = (tca_dt - rec2.epoch_utc).total_seconds() / 3600.0
        within = d_min_km <= config.miss_distance_km

        # 4) 短期交会 vs 非短期交会（低相对速度 / 长时伴飞）判定
        is_non_short = cand.long_term or (v_rel_km_s < config.min_short_term_vrel_km_s)

        if is_non_short:
            encounter_type = "NON_SHORT_TERM"
            non_short_term_events += 1
            if within:
                within_non_short += 1
            b_miss_m = None
            sigma_x_m = None
            sigma_y_m = None
            mahal = None
            in_dilution = None
            hbr_large = None
            pc_alfano = None
            pc_max_alfriend = None
            pc_num_chk = None
            pc_max_chk = None
            risk_level = "NON_SHORT_TERM"
        else:
            encounter_type = "SHORT_TERM"
            short_term_events += 1
            if within:
                within_short += 1

            # 各自 RTN 经验协方差旋至 EME2000 并独立相加
            rot2 = rtn_to_eci_matrix(r2_m, v2_ms)
            cov1_eci = rot1 @ empirical_rtn_covariance_m2(age1_h, config.covariance) @ rot1.T
            cov2_eci = rot2 @ empirical_rtn_covariance_m2(age2_h, config.covariance) @ rot2.T
            cov_rel_eci = cov1_eci + cov2_eci

            b_2d, cov_b = project_to_b_plane(r_rel_m, v_rel_ms, cov_rel_eci)
            xm, ym, sx, sy = to_principal_b_plane(b_2d, cov_b)
            b_miss_m = float(math.hypot(xm, ym))
            sigma_x_m = sx
            sigma_y_m = sy
            mahal = float(math.sqrt((xm / sx) ** 2 + (ym / sy) ** 2))
            in_dilution = is_in_dilution_region(mahal)
            # NASA Appendix N.2 p.66: 当 HBR > 4 * sigma_x 时，某些 Gauss-Chebyshev 近似失准
            hbr_large = config.combined_radius_m > (4.0 * sx)

            # 调用 Orekit 内置短期交会 2D 碰撞概率类
            pc_alfano = float(
                max(0.0, min(1.0, alfano_method.compute(xm, ym, sx, sy, config.combined_radius_m).getValue()))
            )
            # 纯 Python 数值积分与解析公式交叉核对值
            pc_num_chk = foster_2d_pc_numeric(xm, ym, sx, sy, config.combined_radius_m)
            pc_max_chk = alfriend_1999_max_pc_analytic(xm, ym, sx, sy, config.combined_radius_m)

            # 当 d_M 极小（近乎正撞/深度稀释区）时，Alfriend 1999 小圆盘近似公式
            # R^2 / (e * sx * sy * d_M^2) 会超过 1.0，Orekit 13.1 会抛出 MathIllegalArgumentException。
            # 此处做显式保护并钳制到 1.0（物理概率上界）。
            try:
                pc_max_alfriend = float(
                    max(
                        0.0,
                        min(
                            1.0,
                            alfriend_max_method.compute(xm, ym, sx, sy, config.combined_radius_m).getValue(),
                        ),
                    )
                )
            except Exception:
                pc_max_alfriend = pc_max_chk

            # 保证数值一致的保守上界关系 Pc <= Pc_max
            pc_max_alfriend = max(pc_max_alfriend, pc_alfano)
            risk_level = classify_nasa_risk_level(
                miss_distance_m=d_min_m,
                hbr_m=config.combined_radius_m,
                pc=pc_alfano,
                pc_max=pc_max_alfriend,
                in_dilution=in_dilution,
                encounter_type=encounter_type,
            )

        events.append(
            ConjunctionEvent(
                primary_norad=rec1.norad_id,
                primary_name=rec1.name,
                secondary_norad=rec2.norad_id,
                secondary_name=rec2.name,
                primary_regime=rec1.regime,
                secondary_regime=rec2.regime,
                tca_utc=tca_dt.isoformat(),
                tca_offset_s=tca_s,
                miss_distance_km=d_min_km,
                miss_distance_m=d_min_m,
                relative_speed_km_s=v_rel_km_s,
                rtn_r_m=float(dr_rtn_m[0]),
                rtn_t_m=float(dr_rtn_m[1]),
                rtn_n_m=float(dr_rtn_m[2]),
                encounter_type=encounter_type,
                window_duration_s=cand.raw_duration_s,
                coarse_dmin_km=cand.coarse_dmin_km,
                b_miss_m=b_miss_m,
                sigma_x_m=sigma_x_m,
                sigma_y_m=sigma_y_m,
                mahalanobis_dist=mahal,
                in_dilution_region=in_dilution,
                hbr_exceeds_4sigmax=hbr_large,
                nasa_risk_level=risk_level,
                pc_alfano_2005=pc_alfano,
                pc_max_alfriend_1999=pc_max_alfriend,
                pc_numeric_check=pc_num_chk,
                pc_max_analytic_check=pc_max_chk,
                combined_radius_m=config.combined_radius_m,
                primary_age_at_tca_h=age1_h,
                secondary_age_at_tca_h=age2_h,
                within_threshold=within,
            )
        )

    # 先按短期交会优先、再按最小距离升序排列
    events.sort(key=lambda e: (e.encounter_type != "SHORT_TERM", e.miss_distance_km))
    elapsed = time.perf_counter() - t0
    stats = RefinementStats(
        input_windows=len(candidates),
        refined_events=len(events),
        short_term_events=short_term_events,
        non_short_term_events=non_short_term_events,
        within_threshold_short_term=within_short,
        within_threshold_non_short_term=within_non_short,
        elapsed_s=elapsed,
    )
    logger.info(
        "[Stage 5 Orekit 精算] 候选窗=%d | 精算事件=%d（短期=%d [阈值内=%d], 非短期=%d [阈值内=%d]）| 耗时=%.3fs",
        stats.input_windows,
        stats.refined_events,
        stats.short_term_events,
        stats.within_threshold_short_term,
        stats.non_short_term_events,
        stats.within_threshold_non_short_term,
        elapsed,
    )
    return events, stats
