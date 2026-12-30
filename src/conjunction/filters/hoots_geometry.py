"""Stage 2：Hoots 轨道交线几何筛（Geometric / Line-of-Nodes Filter）。

数学原理（基于 Hoots, Crawford & Roehrich 1984 经典几何预筛）：
对于两颗不在同一轨道面的椭圆轨道卫星，它们的轨道面相交于一条通过地心的直线
（相对交线，Relative Line of Nodes）：
    k = w1 × w2,   ||k|| = sin(I_rel)
其中 w_i 是轨道面法向量（单位角动量方向）。两颗卫星只有在同时位于该交线
+k 或 -k 附近时，才有可能接近到筛查距离 D 以内。

关键“零漏检”保守修正（比朴素交线径向差更安全）：
1. 近共面退化保护：若 I_rel <= hoots_coplanar_deg（默认 0.5°），sin(I_rel) 过小，
   轨道面几乎重合，交线位置对摄动极度敏感，直接放行进入时空网格。
2. 高偏心/深空特殊轨道保护：若任一轨道偏心率 e >= hoots_max_eccentricity（默认 0.7），
   SDP4 深空摄动较强且近/远地点变化剧烈，直接放行。
3. 偏离交线角宽度 Δu_arc 与 J2 长期进动角宽度 Δu_J2：
   - 卫星距交线角距离为 α 时，其到对方轨道面的垂直距离约为 r * |sin α| * sin(I_rel)，
     故满足空间距离 <= D 的弧段半宽满足 |sin α_i| <= D / (r_p_i * sin(I_rel))；
   - 预报窗口内 J2 引起的升交点赤经进动 ΔΩ 与近地点幅角漂移 Δω 会使交线与近地点
     相对滑动，叠加 Δu_J2_i = |ω̇_i|·Δt + (|Ω̇_1 - Ω̇_2| / sin(I_rel))·Δt；
   - 在每个交点 ±Δu_total 弧段内计算真近点角 ν 对应的最小/最大半径区间
     [r_min, r_max]，仅当两轨道在 +k 和 -k 两个交点处的径向区间间隙都 > D 时才剔除！
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from ..config import EARTH_RADIUS_KM, J2, ScreeningConfig
from ..tle_loader import SatelliteRecord

logger = logging.getLogger(__name__)


@dataclass
class HootsStats:
    """Stage 2 统计指标。"""

    input_pairs: int
    surviving_pairs: int
    eliminated_by_geometry: int
    bypassed_coplanar: int
    bypassed_high_ecc: int
    filtered_ratio: float
    elapsed_s: float

    def to_dict(self) -> dict:
        return {
            "input_pairs": self.input_pairs,
            "surviving_pairs": self.surviving_pairs,
            "eliminated_by_geometry": self.eliminated_by_geometry,
            "bypassed_coplanar": self.bypassed_coplanar,
            "bypassed_high_ecc": self.bypassed_high_ecc,
            "filtered_ratio": round(self.filtered_ratio, 6),
            "elapsed_s": round(self.elapsed_s, 4),
        }


def _radius_bounds_on_arc(
    p: np.ndarray,
    e: np.ndarray,
    rp: np.ndarray,
    ra: np.ndarray,
    nu_center: np.ndarray,
    delta_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """计算椭圆轨道在真近点角区间 [nu_center - delta_u, nu_center + delta_u] 上的径向极值。

    因为 r(ν) = p / (1 + e cos ν)：
    - 若区间覆盖 ν = 0（近地点），cos ν 最大值为 1 → r_min = r_p；
    - 若区间覆盖 ν = π（远地点），cos ν 最大值为 -1 → r_max = r_a；
    - 否则极值必在两个端点处取得。
    """
    full_circle = delta_u >= math.pi

    # 将相对角度规整到 (-π, π]，判断是否包含 0（近地点）或 π（远地点）
    nu_mod = (nu_center + math.pi) % (2.0 * math.pi) - math.pi
    contains_perigee = full_circle | (np.abs(nu_mod) <= delta_u)

    nu_pi_mod = nu_center % (2.0 * math.pi) - math.pi
    contains_apogee = full_circle | (np.abs(nu_pi_mod) <= delta_u)

    cos_lo = np.cos(nu_center - delta_u)
    cos_hi = np.cos(nu_center + delta_u)
    cos_min = np.where(contains_apogee, -1.0, np.minimum(cos_lo, cos_hi))
    cos_max = np.where(contains_perigee, 1.0, np.maximum(cos_lo, cos_hi))

    r_min = np.where(contains_perigee, rp, p / (1.0 + e * cos_max))
    r_max = np.where(contains_apogee, ra, p / (1.0 + e * cos_min))
    return r_min, r_max


def hoots_line_of_nodes_filter(
    records: list[SatelliteRecord],
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    config: ScreeningConfig,
    chunk_size: int = 200_000,
) -> tuple[np.ndarray, np.ndarray, HootsStats]:
    """执行 Stage 2：Hoots 轨道交线几何筛（分块向量化，控制峰值内存）。"""
    t0 = time.perf_counter()
    total_in = int(idx_i.size)

    if total_in == 0 or not config.enable_hoots:
        stats = HootsStats(total_in, total_in, 0, 0, 0, 0.0, time.perf_counter() - t0)
        return idx_i, idx_j, stats

    # 预先计算每颗卫星的轨道几何向量与 J2 进动率
    a = np.array([r.semi_major_axis_km for r in records], dtype=np.float64)
    e = np.array([r.eccentricity for r in records], dtype=np.float64)
    inc = np.array([r.inclination_rad for r in records], dtype=np.float64)
    raan = np.array([r.raan_rad for r in records], dtype=np.float64)
    argp = np.array([r.arg_perigee_rad for r in records], dtype=np.float64)
    n_rad = np.array([r.mean_motion_rad_s for r in records], dtype=np.float64)
    rp = np.array([r.perigee_radius_km for r in records], dtype=np.float64)
    ra = np.array([r.apogee_radius_km for r in records], dtype=np.float64)
    age_s = np.array([abs(r.age_hours) * 3600.0 for r in records], dtype=np.float64)

    p = a * (1.0 - e * e)
    sin_i = np.sin(inc)
    cos_i = np.cos(inc)
    sin_o = np.sin(raan)
    cos_o = np.cos(raan)

    # 单位轨道面法向量 w_i、升交点单位向量 n_i、面内正交向量 m_i = w_i × n_i
    w = np.stack([sin_i * sin_o, -sin_i * cos_o, cos_i], axis=1)
    node_vec = np.stack([cos_o, sin_o, np.zeros_like(cos_o)], axis=1)
    m_vec = np.stack([-cos_i * sin_o, cos_i * cos_o, sin_i], axis=1)

    # J2 长期进动角速度 [rad/s]
    j2_factor = 1.5 * J2 * (EARTH_RADIUS_KM / p) ** 2 * n_rad
    raan_dot = -j2_factor * cos_i
    argp_dot = 0.5 * j2_factor * (5.0 * cos_i * cos_i - 1.0)
    # 预报窗口内每颗星距离历元的最大时间跨度 [s]
    dt_max = age_s + config.duration_hours * 3600.0

    sin_coplanar = math.sin(math.radians(config.hoots_coplanar_deg))
    d_tol = config.miss_distance_km + config.hoots_extra_margin_km

    keep_i_chunks: list[np.ndarray] = []
    keep_j_chunks: list[np.ndarray] = []
    bypassed_coplanar = 0
    bypassed_high_ecc = 0
    eliminated = 0

    for start in range(0, total_in, chunk_size):
        end = min(start + chunk_size, total_in)
        i_c = idx_i[start:end]
        j_c = idx_j[start:end]

        # 高偏心率/深空特殊轨道直接放行，避免 SDP4 摄动导致几何近似失真
        high_ecc_mask = (e[i_c] >= config.hoots_max_eccentricity) | (
            e[j_c] >= config.hoots_max_eccentricity
        )
        # 相对交线矢量 k = w1 × w2
        k_vec = np.cross(w[i_c], w[j_c])
        sin_irel = np.linalg.norm(k_vec, axis=1)
        coplanar_mask = (~high_ecc_mask) & (sin_irel <= sin_coplanar)

        bypassed_high_ecc += int(high_ecc_mask.sum())
        bypassed_coplanar += int(coplanar_mask.sum())

        bypass_mask = high_ecc_mask | coplanar_mask
        check_mask = ~bypass_mask

        keep_chunk = bypass_mask.copy()

        if np.any(check_mask):
            ci = i_c[check_mask]
            cj = j_c[check_mask]
            s_irel = sin_irel[check_mask]
            k_unit = k_vec[check_mask] / s_irel[:, None]

            # 交点 +k 在各自轨道面内的纬度幅角 u_1, u_2
            u1 = np.arctan2(np.einsum("ij,ij->i", k_unit, m_vec[ci]), np.einsum("ij,ij->i", k_unit, node_vec[ci]))
            u2 = np.arctan2(np.einsum("ij,ij->i", k_unit, m_vec[cj]), np.einsum("ij,ij->i", k_unit, node_vec[cj]))

            # 距交线的安全弧段半宽（空间垂直距 <= d_tol 对应 arcsin）+ J2 进动/近地点漂移裕量
            sin_arc1 = np.minimum(1.0, d_tol / (rp[ci] * s_irel))
            sin_arc2 = np.minimum(1.0, d_tol / (rp[cj] * s_irel))
            d_omega_rel = np.abs(raan_dot[ci] - raan_dot[cj])
            dt_pair = np.maximum(dt_max[ci], dt_max[cj])
            # 交线方向受相对升交点进动与自身倾角影响的保守角漂移（钳制在 π）
            du_nodal = (d_omega_rel * dt_pair) / s_irel

            du1 = np.minimum(math.pi, np.arcsin(sin_arc1) + np.abs(argp_dot[ci]) * dt_max[ci] + du_nodal)
            du2 = np.minimum(math.pi, np.arcsin(sin_arc2) + np.abs(argp_dot[cj]) * dt_max[cj] + du_nodal)

            # 交点 +k（升/降交点之一）与 -k（相差 π）两处分别求最小径向间隙
            nu1_pos = u1 - argp[ci]
            nu2_pos = u2 - argp[cj]
            r1_min_p, r1_max_p = _radius_bounds_on_arc(p[ci], e[ci], rp[ci], ra[ci], nu1_pos, du1)
            r2_min_p, r2_max_p = _radius_bounds_on_arc(p[cj], e[cj], rp[cj], ra[cj], nu2_pos, du2)
            gap_pos = np.maximum(0.0, np.maximum(r1_min_p, r2_min_p) - np.minimum(r1_max_p, r2_max_p))

            nu1_neg = nu1_pos + math.pi
            nu2_neg = nu2_pos + math.pi
            r1_min_n, r1_max_n = _radius_bounds_on_arc(p[ci], e[ci], rp[ci], ra[ci], nu1_neg, du1)
            r2_min_n, r2_max_n = _radius_bounds_on_arc(p[cj], e[cj], rp[cj], ra[cj], nu2_neg, du2)
            gap_neg = np.maximum(0.0, np.maximum(r1_min_n, r2_min_n) - np.minimum(r1_max_n, r2_max_n))

            pass_geom = np.minimum(gap_pos, gap_neg) <= d_tol
            keep_chunk[check_mask] = pass_geom
            eliminated += int((~pass_geom).sum())

        if np.any(keep_chunk):
            keep_i_chunks.append(i_c[keep_chunk])
            keep_j_chunks.append(j_c[keep_chunk])

    if keep_i_chunks:
        out_i = np.concatenate(keep_i_chunks)
        out_j = np.concatenate(keep_j_chunks)
    else:
        out_i = np.empty(0, dtype=np.int32)
        out_j = np.empty(0, dtype=np.int32)

    surviving = int(out_i.size)
    filtered_ratio = 1.0 - (surviving / total_in) if total_in > 0 else 1.0
    elapsed = time.perf_counter() - t0
    stats = HootsStats(
        total_in,
        surviving,
        eliminated,
        bypassed_coplanar,
        bypassed_high_ecc,
        filtered_ratio,
        elapsed,
    )
    logger.info(
        "[Stage 2 Hoots 几何筛] 输入=%d | 保留=%d | 几何剔除=%d | "
        "近共面放行=%d | 高偏心放行=%d | 过滤率=%.2f%% | 耗时=%.3fs",
        total_in,
        surviving,
        eliminated,
        bypassed_coplanar,
        bypassed_high_ecc,
        filtered_ratio * 100.0,
        elapsed,
    )
    return out_i, out_j, stats
