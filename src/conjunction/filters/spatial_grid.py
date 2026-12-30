"""Stage 3：三维均匀时空网格索引（Uniform 3D Spatial Hash Grid）。

算法思路：
1. 仅对在 Stage 2 中存活下来的“活跃卫星”调用 ``sgp4.api.SatrecArray``（C 内核向量化）
   批量推演 TEME 惯性系位置/速度，跳过所有已被几何筛淘汰的孤立卫星。
2. 动态确定网格单元边长 L_cell（兼容 LEO / MEO / GEO / HEO 全轨道域）：
       v_rel_max = 2 * max_i ||v_i(t_k)||
       L_cell    = miss_distance_km + v_rel_max * (step_seconds / 2) + grid_extra_margin_km
   只要任意两颗卫星在区间 [t_k - Δt/2, t_k + Δt/2] 内最小距离 <= miss_distance_km，
   它们在采样时刻 t_k 的距离必定 <= L_cell，从而必定落在**同一网格或相邻 26 格**内！
3. 对每个时间步，仅检查同格 + 13 个半空间邻格（共 14 个方向，避免无序对重复检查），
   使用精确无冲突的 int64 打包坐标键（21 位/轴）实现 O(1) 哈希索引。
4. 立即将邻格命中对与 Stage 1–2 的允许集合（sorted uint64 pair key）求交，
   直接产出带位置/速度快照的 ``GridHitBatch`` 供 Stage 4 Smart Sieve 精简。
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from sgp4.api import SatrecArray, jday

from ..config import ScreeningConfig
from ..tle_loader import SatelliteRecord

logger = logging.getLogger(__name__)

# 21 位有符号偏移，支持每轴网格索引范围 [-1,048,576, +1,048,575]（远超地球/GEO/HEO 尺度）
_GRID_OFFSET = 1 << 20
_SHIFT_Y = 21
_SHIFT_Z = 42

# 13 个正向半空间邻居偏移（覆盖全部 26 邻域且每对相邻网格只被访问一次）
_HALF_NEIGHBOR_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (1, 1, 0),
    (1, -1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (-1, 0, 1),
    (0, 1, 1),
    (0, -1, 1),
    (1, 1, 1),
    (1, -1, 1),
    (-1, 1, 1),
    (-1, -1, 1),
)


@dataclass
class GridHitBatch:
    """保存 Stage 3 命中的全部 (global_i, global_j, step_idx) 及其 TEME 位置/速度快照。"""

    global_i: np.ndarray     # int32 [H]
    global_j: np.ndarray     # int32 [H]
    step_idx: np.ndarray     # int32 [H]
    t_offset_s: np.ndarray   # float64 [H]
    r1_km: np.ndarray        # float64 [H, 3]
    v1_km_s: np.ndarray      # float64 [H, 3]
    r2_km: np.ndarray        # float64 [H, 3]
    v2_km_s: np.ndarray      # float64 [H, 3]

    def __len__(self) -> int:
        return int(self.global_i.size)


@dataclass
class GridStats:
    """Stage 3 统计指标。"""

    active_satellites: int
    num_steps: int
    step_seconds: float
    avg_cell_size_km: float
    max_cell_size_km: float
    max_vrel_km_s: float
    sgp4_step_errors: int
    raw_neighbor_pair_steps: int
    active_pair_hits: int
    propagation_elapsed_s: float
    hashing_elapsed_s: float
    total_elapsed_s: float

    def to_dict(self) -> dict:
        return {
            "active_satellites": self.active_satellites,
            "num_steps": self.num_steps,
            "step_seconds": self.step_seconds,
            "avg_cell_size_km": round(self.avg_cell_size_km, 2),
            "max_cell_size_km": round(self.max_cell_size_km, 2),
            "max_vrel_km_s": round(self.max_vrel_km_s, 3),
            "sgp4_step_errors": self.sgp4_step_errors,
            "raw_neighbor_pair_steps": self.raw_neighbor_pair_steps,
            "active_pair_hits": self.active_pair_hits,
            "propagation_elapsed_s": round(self.propagation_elapsed_s, 4),
            "hashing_elapsed_s": round(self.hashing_elapsed_s, 4),
            "total_elapsed_s": round(self.total_elapsed_s, 4),
        }


def _pack_cell_key(ix: int, iy: int, iz: int) -> int:
    return (ix + _GRID_OFFSET) | ((iy + _GRID_OFFSET) << _SHIFT_Y) | ((iz + _GRID_OFFSET) << _SHIFT_Z)


def _pack_pair_keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """将满足 a < b 的 int32 局部索引对打包为 uint64，便于极速集合求交。"""
    return (a.astype(np.uint64) << 32) | b.astype(np.uint64)


def propagate_and_spatial_grid_filter(
    records: list[SatelliteRecord],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    reference_time_utc: datetime,
    config: ScreeningConfig,
    time_chunk_steps: int = 256,
) -> tuple[GridHitBatch, GridStats]:
    """执行 Stage 3：sgp4 批量推演 + 三维均匀空间哈希网格筛选。"""
    t_total_start = time.perf_counter()

    if reference_time_utc.tzinfo is None:
        reference_time_utc = reference_time_utc.replace(tzinfo=timezone.utc)
    else:
        reference_time_utc = reference_time_utc.astimezone(timezone.utc)

    duration_s = config.duration_hours * 3600.0
    step_s = config.step_seconds
    num_steps = int(np.floor(duration_s / step_s)) + 1
    t_offsets = np.arange(num_steps, dtype=np.float64) * step_s

    def _empty_batch() -> GridHitBatch:
        return GridHitBatch(
            global_i=np.empty(0, dtype=np.int32),
            global_j=np.empty(0, dtype=np.int32),
            step_idx=np.empty(0, dtype=np.int32),
            t_offset_s=np.empty(0, dtype=np.float64),
            r1_km=np.empty((0, 3), dtype=np.float64),
            v1_km_s=np.empty((0, 3), dtype=np.float64),
            r2_km=np.empty((0, 3), dtype=np.float64),
            v2_km_s=np.empty((0, 3), dtype=np.float64),
        )

    if pair_i.size == 0 or num_steps == 0:
        stats = GridStats(0, num_steps, step_s, 0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0.0, time.perf_counter() - t_total_start)
        return _empty_batch(), stats

    # 提取出现在 Stage 2 候选对中的活跃卫星子集，并重映射为紧凑局部索引 0..M-1
    active_global = np.unique(np.concatenate([pair_i, pair_j]))
    m_active = int(active_global.size)
    local_i = np.searchsorted(active_global, pair_i).astype(np.int32)
    local_j = np.searchsorted(active_global, pair_j).astype(np.int32)
    # 排序后的允许 pair key，用于快速判定网格命中对是否已通过 Stage 1–2
    allowed_keys_sorted = np.sort(_pack_pair_keys(local_i, local_j))
    allowed_key_set = set(allowed_keys_sorted.tolist())

    sat_array = SatrecArray([records[int(g)].satrec for g in active_global])

    # 计算基准儒略日 (jd0, fr0)
    jd0, fr0 = jday(
        reference_time_utc.year,
        reference_time_utc.month,
        reference_time_utc.day,
        reference_time_utc.hour,
        reference_time_utc.minute,
        reference_time_utc.second + reference_time_utc.microsecond * 1e-6,
    )

    # 预计算 14 个半空间邻居在打包键中的固定增量，省去内层移位计算
    neighbor_key_deltas = [
        dx + (dy << _SHIFT_Y) + (dz << _SHIFT_Z) for dx, dy, dz in _HALF_NEIGHBOR_OFFSETS
    ]

    hit_gi: list[int] = []
    hit_gj: list[int] = []
    hit_step: list[int] = []
    hit_t: list[float] = []
    hit_r1: list[np.ndarray] = []
    hit_v1: list[np.ndarray] = []
    hit_r2: list[np.ndarray] = []
    hit_v2: list[np.ndarray] = []

    prop_elapsed = 0.0
    hash_elapsed = 0.0
    sgp4_errors = 0
    raw_neighbor_pairs = 0
    cell_size_sum = 0.0
    max_cell_size = 0.0
    max_vrel = 0.0
    steps_with_valid_v = 0

    base_cell_km = config.miss_distance_km + config.grid_extra_margin_km
    active_global_list = active_global.tolist()

    # 按小时间块推演，避免 N 很大时一次分配过多内存（仍保持代码直观易读）
    for c_start in range(0, num_steps, time_chunk_steps):
        c_end = min(c_start + time_chunk_steps, num_steps)
        t_chunk = t_offsets[c_start:c_end]
        jd_arr = np.full(t_chunk.size, jd0, dtype=np.float64)
        fr_arr = fr0 + t_chunk / 86400.0

        t_p0 = time.perf_counter()
        # 返回形状: err [M, C], r [M, C, 3], v [M, C, 3]
        err_arr, r_arr, v_arr = sat_array.sgp4(jd_arr, fr_arr)
        prop_elapsed += time.perf_counter() - t_p0

        t_h0 = time.perf_counter()
        for local_step in range(t_chunk.size):
            global_step = c_start + local_step
            t_sec = float(t_chunk[local_step])
            errs = err_arr[:, local_step]
            valid_mask = errs == 0
            err_count = int(m_active - np.count_nonzero(valid_mask))
            sgp4_errors += err_count
            if np.count_nonzero(valid_mask) < 2:
                continue

            r_step = r_arr[:, local_step, :]
            v_step = v_arr[:, local_step, :]

            # 按本步活跃卫星实际最大速度动态确定网格边长（自动覆盖 HEO 高速近地点）
            valid_indices = np.flatnonzero(valid_mask)
            v_valid = v_step[valid_indices]
            v_max = float(np.sqrt(np.max(np.sum(v_valid * v_valid, axis=1))))
            v_rel_max = 2.0 * v_max
            cell_size_km = base_cell_km + v_rel_max * (0.5 * step_s)
            cell_size_sq = cell_size_km * cell_size_km

            cell_size_sum += cell_size_km
            steps_with_valid_v += 1
            if cell_size_km > max_cell_size:
                max_cell_size = cell_size_km
            if v_rel_max > max_vrel:
                max_vrel = v_rel_max

            inv_cell = 1.0 / cell_size_km
            ix = np.floor(r_step[valid_indices, 0] * inv_cell).astype(np.int64)
            iy = np.floor(r_step[valid_indices, 1] * inv_cell).astype(np.int64)
            iz = np.floor(r_step[valid_indices, 2] * inv_cell).astype(np.int64)
            keys = (ix + _GRID_OFFSET) | ((iy + _GRID_OFFSET) << _SHIFT_Y) | ((iz + _GRID_OFFSET) << _SHIFT_Z)

            # 构建稀疏空间哈希表：只存储有人占据的网格
            buckets: dict[int, list[int]] = defaultdict(list)
            for idx_local, key_val in zip(valid_indices.tolist(), keys.tolist()):
                buckets[key_val].append(idx_local)

            # 遍历每个非空网格：检查同格内部组合 + 14 个半空间相邻格
            for cell_key, sats_in_cell in buckets.items():
                k_len = len(sats_in_cell)
                # 1) 同格内两两组合
                if k_len > 1:
                    for p1 in range(k_len):
                        a = sats_in_cell[p1]
                        ra = r_step[a]
                        for p2 in range(p1 + 1, k_len):
                            b = sats_in_cell[p2]
                            raw_neighbor_pairs += 1
                            if a < b:
                                pk = (a << 32) | b
                                lo, hi = a, b
                            else:
                                pk = (b << 32) | a
                                lo, hi = b, a
                            if pk in allowed_key_set:
                                dr = r_step[b] - ra
                                if float(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) <= cell_size_sq:
                                    hit_gi.append(active_global_list[lo])
                                    hit_gj.append(active_global_list[hi])
                                    hit_step.append(global_step)
                                    hit_t.append(t_sec)
                                    hit_r1.append(r_step[lo].copy())
                                    hit_v1.append(v_step[lo].copy())
                                    hit_r2.append(r_step[hi].copy())
                                    hit_v2.append(v_step[hi].copy())

                # 2) 半空间相邻格组合
                for delta in neighbor_key_deltas:
                    nbr = buckets.get(cell_key + delta)
                    if nbr is None:
                        continue
                    for a in sats_in_cell:
                        ra = r_step[a]
                        for b in nbr:
                            raw_neighbor_pairs += 1
                            if a < b:
                                pk = (a << 32) | b
                                lo, hi = a, b
                            else:
                                pk = (b << 32) | a
                                lo, hi = b, a
                            if pk in allowed_key_set:
                                dr = r_step[b] - ra
                                if float(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) <= cell_size_sq:
                                    hit_gi.append(active_global_list[lo])
                                    hit_gj.append(active_global_list[hi])
                                    hit_step.append(global_step)
                                    hit_t.append(t_sec)
                                    hit_r1.append(r_step[lo].copy())
                                    hit_v1.append(v_step[lo].copy())
                                    hit_r2.append(r_step[hi].copy())
                                    hit_v2.append(v_step[hi].copy())

        hash_elapsed += time.perf_counter() - t_h0

    if hit_gi:
        batch = GridHitBatch(
            global_i=np.array(hit_gi, dtype=np.int32),
            global_j=np.array(hit_gj, dtype=np.int32),
            step_idx=np.array(hit_step, dtype=np.int32),
            t_offset_s=np.array(hit_t, dtype=np.float64),
            r1_km=np.vstack(hit_r1),
            v1_km_s=np.vstack(hit_v1),
            r2_km=np.vstack(hit_r2),
            v2_km_s=np.vstack(hit_v2),
        )
    else:
        batch = _empty_batch()

    avg_cell = cell_size_sum / steps_with_valid_v if steps_with_valid_v > 0 else 0.0
    total_elapsed = time.perf_counter() - t_total_start
    stats = GridStats(
        active_satellites=m_active,
        num_steps=num_steps,
        step_seconds=step_s,
        avg_cell_size_km=avg_cell,
        max_cell_size_km=max_cell_size,
        max_vrel_km_s=max_vrel,
        sgp4_step_errors=sgp4_errors,
        raw_neighbor_pair_steps=raw_neighbor_pairs,
        active_pair_hits=len(batch),
        propagation_elapsed_s=prop_elapsed,
        hashing_elapsed_s=hash_elapsed,
        total_elapsed_s=total_elapsed,
    )
    logger.info(
        "[Stage 3 时空网格] 活跃星=%d | 步数=%d (Δt=%.1fs) | 均网格边长=%.1fkm | "
        "最大v_rel=%.2fkm/s | 邻格检查对步=%d | 几何∩网格命中=%d | "
        "推演=%.3fs / 哈希=%.3fs / 总=%.3fs",
        m_active,
        num_steps,
        step_s,
        avg_cell,
        max_vrel,
        raw_neighbor_pairs,
        len(batch),
        prop_elapsed,
        hash_elapsed,
        total_elapsed,
    )
    return batch, stats
