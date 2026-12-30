"""Stage 4：Smart Sieve 保守下界剪枝与候选交会时间窗合并。

算法思路（Alfano 2005 Smart Sieve 的核心局部判定）：
对于 Stage 3 网格命中的每个 (i, j, t_k) 快照，设相对位置 r = r2 - r1、
相对速度 v = v2 - v1。在半步区间 τ ∈ [-Δt/2, +Δt/2] 内：
1. 若忽略加速度，匀速直线外推的最小距离出现在：
       τ* = clip( -(r · v) / ||v||²,  -Δt/2,  +Δt/2 )
       d_lin = ||r + v · τ*||
2. 计入二体地心引力差造成的相对加速度保守上界：
       a_rel_max = μ / ||r1||² + μ / ||r2||²
   则在半步长内的最大偏离距离不超过：
       Δd_acc = 0.5 * a_rel_max * (Δt / 2)²
3. 得到该时间区间内真实最小距离的保守下界：
       d_lb = max(0, d_lin - Δd_acc)
   若 d_lb <= miss_distance_km + sieve_extra_margin_km，则保留该命中。

窗口合并与长时伴飞保护：
同一对卫星在连续多个时间步（间隔 <= max_merge_gap_steps + 1）的命中被合并为一个
``CandidateWindow``，并前后各外扩 ``window_padding_steps`` 个步长交给 Orekit 精算。
若合并前的连续命中时长超过 ``max_short_term_window_s``（默认 20 min），
标记 ``long_term=True``（编队/对接/GEO 共位），避免淹没短期高速交会结果。
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..config import MU_KM3_S2, ScreeningConfig
from .spatial_grid import GridHitBatch

logger = logging.getLogger(__name__)


@dataclass
class CandidateWindow:
    """合并后的候选交会时间窗，准备送入 Stage 5 Orekit 精算。"""

    global_i: int
    global_j: int
    t_start_s: float        # 相对 reference_time_utc 的窗口起点（含外扩）[s]
    t_end_s: float          # 相对 reference_time_utc 的窗口终点（含外扩）[s]
    raw_duration_s: float   # 合并前实际命中时长 [s]
    coarse_dmin_km: float   # 粗筛估计的最小距离（线性/瞬时最小值）[km]
    coarse_tca_s: float     # 粗筛估计的最接近时刻 [s]
    hit_steps: int          # 命中的时间步总数
    long_term: bool         # True 表示持续过长，属伴飞/对接/GEO 共位等非短期交会


@dataclass
class SieveStats:
    """Stage 4 统计指标。"""

    input_hit_steps: int
    surviving_hit_steps: int
    merged_windows: int
    short_term_windows: int
    long_term_windows: int
    unique_pairs: int
    filtered_ratio: float
    elapsed_s: float

    def to_dict(self) -> dict:
        return {
            "input_hit_steps": self.input_hit_steps,
            "surviving_hit_steps": self.surviving_hit_steps,
            "merged_windows": self.merged_windows,
            "short_term_windows": self.short_term_windows,
            "long_term_windows": self.long_term_windows,
            "unique_pairs": self.unique_pairs,
            "filtered_ratio": round(self.filtered_ratio, 6),
            "elapsed_s": round(self.elapsed_s, 4),
        }


def smart_sieve_and_merge(
    hits: GridHitBatch,
    config: ScreeningConfig,
) -> tuple[list[CandidateWindow], SieveStats]:
    """执行 Stage 4：Smart Sieve 保守下界判定与时间窗合并。"""
    t0 = time.perf_counter()
    num_hits = len(hits)

    if num_hits == 0:
        stats = SieveStats(0, 0, 0, 0, 0, 0, 1.0, time.perf_counter() - t0)
        return [], stats

    half_dt = 0.5 * config.step_seconds
    duration_s = config.duration_hours * 3600.0
    threshold = config.miss_distance_km + config.sieve_extra_margin_km

    r_rel = hits.r2_km - hits.r1_km
    v_rel = hits.v2_km_s - hits.v1_km_s
    r_dot_v = np.einsum("ij,ij->i", r_rel, v_rel)
    v_sq = np.einsum("ij,ij->i", v_rel, v_rel)

    if config.enable_smart_sieve:
        tau_star = np.zeros(num_hits, dtype=np.float64)
        nonzero = v_sq > 1e-12
        tau_star[nonzero] = np.clip(-r_dot_v[nonzero] / v_sq[nonzero], -half_dt, half_dt)

        r_closest = r_rel + v_rel * tau_star[:, None]
        d_lin = np.linalg.norm(r_closest, axis=1)

        # 二体引力差加速度保守上界：a_rel <= GM/r1^2 + GM/r2^2
        r1_sq = np.einsum("ij,ij->i", hits.r1_km, hits.r1_km)
        r2_sq = np.einsum("ij,ij->i", hits.r2_km, hits.r2_km)
        a_rel_max = MU_KM3_S2 / np.maximum(r1_sq, 1.0) + MU_KM3_S2 / np.maximum(r2_sq, 1.0)
        accel_margin = 0.5 * a_rel_max * (half_dt * half_dt)

        d_lb = np.maximum(0.0, d_lin - accel_margin)
        keep_mask = d_lb <= threshold
        est_dmin = d_lin
        est_tca = hits.t_offset_s + tau_star
    else:
        # 关闭 Smart Sieve 时保留所有网格命中步，方便对比加速与过滤效果
        d_now = np.linalg.norm(r_rel, axis=1)
        keep_mask = np.ones(num_hits, dtype=bool)
        est_dmin = d_now
        est_tca = hits.t_offset_s

    surviving_idx = np.flatnonzero(keep_mask)
    surviving_count = int(surviving_idx.size)

    # 按卫星对分组，再按时间步合并连续命中为交会时间窗
    by_pair: dict[tuple[int, int], list[tuple[int, float, float, float]]] = defaultdict(list)
    for k in surviving_idx.tolist():
        pair = (int(hits.global_i[k]), int(hits.global_j[k]))
        by_pair[pair].append(
            (int(hits.step_idx[k]), float(hits.t_offset_s[k]), float(est_dmin[k]), float(est_tca[k]))
        )

    padding_s = config.window_padding_steps * config.step_seconds
    max_step_diff = config.max_merge_gap_steps + 1

    windows: list[CandidateWindow] = []
    long_term_count = 0

    for (gi, gj), entries in by_pair.items():
        entries.sort(key=lambda x: x[0])
        # 初始化首个分段
        cur_start_step = entries[0][0]
        cur_end_step = entries[0][0]
        cur_start_t = entries[0][1]
        cur_end_t = entries[0][1]
        cur_min_d = entries[0][2]
        cur_min_tca = entries[0][3]
        cur_hits = 1

        def _flush() -> None:
            nonlocal long_term_count
            raw_dur = cur_end_t - cur_start_t
            is_long = raw_dur > config.max_short_term_window_s
            if is_long:
                long_term_count += 1
            windows.append(
                CandidateWindow(
                    global_i=gi,
                    global_j=gj,
                    t_start_s=max(0.0, cur_start_t - padding_s),
                    t_end_s=min(duration_s, cur_end_t + padding_s),
                    raw_duration_s=raw_dur,
                    coarse_dmin_km=cur_min_d,
                    coarse_tca_s=max(0.0, min(duration_s, cur_min_tca)),
                    hit_steps=cur_hits,
                    long_term=is_long,
                )
            )

        for step_val, t_val, d_val, tca_val in entries[1:]:
            if step_val - cur_end_step <= max_step_diff:
                cur_end_step = step_val
                cur_end_t = t_val
                cur_hits += 1
                if d_val < cur_min_d:
                    cur_min_d = d_val
                    cur_min_tca = tca_val
            else:
                _flush()
                cur_start_step = step_val
                cur_end_step = step_val
                cur_start_t = t_val
                cur_end_t = t_val
                cur_min_d = d_val
                cur_min_tca = tca_val
                cur_hits = 1
        _flush()

    windows.sort(key=lambda w: (w.long_term, w.coarse_dmin_km))
    filtered_ratio = 1.0 - (surviving_count / num_hits) if num_hits > 0 else 1.0
    elapsed = time.perf_counter() - t0
    stats = SieveStats(
        input_hit_steps=num_hits,
        surviving_hit_steps=surviving_count,
        merged_windows=len(windows),
        short_term_windows=len(windows) - long_term_count,
        long_term_windows=long_term_count,
        unique_pairs=len(by_pair),
        filtered_ratio=filtered_ratio,
        elapsed_s=elapsed,
    )
    logger.info(
        "[Stage 4 Smart Sieve] 输入命中步=%d | 保留步=%d | 过滤率=%.2f%% | "
        "合并窗口=%d（短期=%d, 长时伴飞=%d, 独立对=%d）| 耗时=%.3fs",
        num_hits,
        surviving_count,
        filtered_ratio * 100.0,
        len(windows),
        stats.short_term_windows,
        long_term_count,
        len(by_pair),
        elapsed,
    )
    return windows, stats
