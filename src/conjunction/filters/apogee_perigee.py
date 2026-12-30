"""Stage 1：近远地点高度包络筛（Apogee-Perigee Filter）。

核心思想：
卫星受地球引力及摄动影响，在预报窗口内其地心距 r(t) 始终落在近地点 r_p
与远地点 r_a 构成的径向壳层 [r_p - Δ, r_a + Δ] 内。
如果两颗卫星的径向壳层完全不相交（即使一方在远地点、另一方在近地点，
两者距离仍大于阈值 + 安全余量），则它们在整个预报窗口内不可能发生交会。

实现技巧（排序扫描线 Sweep-Line）：
将所有卫星按有效近地点 r_p_eff 升序排列。对于任意排序位置 k 的卫星，
只可能与后续满足 r_p_eff[m] <= r_a_eff[k] 的卫星 m > k 重叠。
借助 ``np.searchsorted`` 可在 O(N log N + K) 时间内精确找到所有重叠对，
避免了对全部 N*(N-1)/2 对做显式两两判断。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..config import ScreeningConfig
from ..tle_loader import SatelliteRecord

logger = logging.getLogger(__name__)


@dataclass
class ApogeePerigeeStats:
    """Stage 1 统计指标。"""

    num_satellites: int
    total_possible_pairs: int
    surviving_pairs: int
    filtered_ratio: float
    elapsed_s: float

    def to_dict(self) -> dict:
        return {
            "num_satellites": self.num_satellites,
            "total_possible_pairs": self.total_possible_pairs,
            "surviving_pairs": self.surviving_pairs,
            "filtered_ratio": round(self.filtered_ratio, 6),
            "elapsed_s": round(self.elapsed_s, 4),
        }


def compute_radial_margin_km(rec: SatelliteRecord, config: ScreeningConfig) -> float:
    """计算单颗卫星在近/远地点包络上应附加的安全余量 Δ_i [km]。

    当两颗星各自向外扩展 Δ_i 与 Δ_j 时，两者允许的最大径向间隙为：
        Δ_i + Δ_j = miss_distance_km + ap_extra_margin_km
                    + (e_i + e_j) * ap_eccentricity_margin_scale
                    + age_term_i + age_term_j
    由此覆盖：
    - 筛查距离阈值 miss_distance_km（每侧各占一半）；
    - J2 短周期/长期摄动造成的近远地点半径波动；
    - 高偏心率轨道的 SGP4/SDP4 解析误差放大；
    - 大气阻力引起的高度缓慢衰减（按历元年龄 + 预报时长线性增长）。
    """
    total_days = (abs(rec.age_hours) + config.duration_hours) / 24.0
    return (
        0.5 * config.miss_distance_km
        + 0.5 * config.ap_extra_margin_km
        + rec.eccentricity * config.ap_eccentricity_margin_scale
        + total_days * config.ap_age_margin_km_per_day
    )


def apogee_perigee_filter(
    records: list[SatelliteRecord],
    config: ScreeningConfig,
    primary_indices: Optional[set[int]] = None,
) -> tuple[np.ndarray, np.ndarray, ApogeePerigeeStats]:
    """执行 Stage 1：Apogee-Perigee 高度包络筛。

    Args:
        records: Stage 0 保留的有效卫星列表。
        config: 全局配置。
        primary_indices: 可选的主星索引集合（One-vs-All 模式）。若为 None 则执行 All-vs-All。

    Returns:
        (idx_i, idx_j, stats)：满足 ``idx_i < idx_j`` 的原始索引数组对及统计信息。
    """
    t0 = time.perf_counter()
    n = len(records)

    if primary_indices is None:
        total_pairs = n * (n - 1) // 2
    else:
        p = len(primary_indices)
        # 主星对背景星 + 主星两两之间
        total_pairs = p * (n - p) + p * (p - 1) // 2

    if n < 2:
        empty = np.empty(0, dtype=np.int32)
        stats = ApogeePerigeeStats(n, total_pairs, 0, 1.0, time.perf_counter() - t0)
        return empty, empty, stats

    rp = np.array([r.perigee_radius_km for r in records], dtype=np.float64)
    ra = np.array([r.apogee_radius_km for r in records], dtype=np.float64)
    margins = np.array([compute_radial_margin_km(r, config) for r in records], dtype=np.float64)

    rp_eff = rp - margins
    ra_eff = ra + margins

    # One-vs-All 子集模式：直接向量化比较主星与全部卫星，复杂度仅 O(|P| * N)
    if primary_indices is not None:
        pi_list: list[np.ndarray] = []
        pj_list: list[np.ndarray] = []
        all_idx = np.arange(n, dtype=np.int32)
        for p_idx in sorted(primary_indices):
            overlap = (np.maximum(rp_eff[p_idx], rp_eff) <= np.minimum(ra_eff[p_idx], ra_eff))
            overlap[p_idx] = False
            # 避免两颗主星被重复记录两次
            if len(primary_indices) > 1:
                for other_p in primary_indices:
                    if other_p < p_idx:
                        overlap[other_p] = False
            matches = all_idx[overlap]
            if matches.size > 0:
                a = np.minimum(p_idx, matches)
                b = np.maximum(p_idx, matches)
                pi_list.append(a.astype(np.int32, copy=False))
                pj_list.append(b.astype(np.int32, copy=False))

        if pi_list:
            idx_i = np.concatenate(pi_list)
            idx_j = np.concatenate(pj_list)
        else:
            idx_i = np.empty(0, dtype=np.int32)
            idx_j = np.empty(0, dtype=np.int32)
    else:
        # All-vs-All 模式：按有效近地点升序排序后使用二分搜索扫描线
        order = np.argsort(rp_eff, kind="mergesort")
        rp_sorted = rp_eff[order]
        ra_sorted = ra_eff[order]

        # 对于第 k 颗卫星，其有效远地点所能覆盖的最远近地点索引（开区间右端）
        ends = np.searchsorted(rp_sorted, ra_sorted, side="right")
        starts = np.arange(n, dtype=np.int64) + 1
        counts = np.maximum(0, ends - starts)
        total_surv = int(counts.sum())

        if total_surv == 0:
            idx_i = np.empty(0, dtype=np.int32)
            idx_j = np.empty(0, dtype=np.int32)
        else:
            # 纯 NumPy 向量化展开所有 (k, m) 索引，避免 Python 双层循环
            left_pos = np.repeat(np.arange(n, dtype=np.int32), counts)
            # 组内偏移 0, 1, ..., counts[k]-1
            group_starts = np.cumsum(counts) - counts
            local_offsets = np.arange(total_surv, dtype=np.int64) - np.repeat(group_starts, counts)
            right_pos = (np.repeat(starts, counts) + local_offsets).astype(np.int32)

            orig_a = order[left_pos].astype(np.int32, copy=False)
            orig_b = order[right_pos].astype(np.int32, copy=False)
            # 统一保证 idx_i < idx_j，便于后续模块用无序对键去重
            idx_i = np.minimum(orig_a, orig_b)
            idx_j = np.maximum(orig_a, orig_b)

    surviving = int(idx_i.size)
    filtered_ratio = 1.0 - (surviving / total_pairs) if total_pairs > 0 else 1.0
    elapsed = time.perf_counter() - t0
    stats = ApogeePerigeeStats(n, total_pairs, surviving, filtered_ratio, elapsed)
    logger.info(
        "[Stage 1 Apogee-Perigee] 总候选对=%d | 保留=%d | 过滤率=%.2f%% | 耗时=%.3fs",
        total_pairs,
        surviving,
        filtered_ratio * 100.0,
        elapsed,
    )
    return idx_i, idx_j, stats
