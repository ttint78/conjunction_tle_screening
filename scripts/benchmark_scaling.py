"""多规模粗筛性能基准测试脚本与 30,000 目标耗时外推。

功能：
1. 使用真实 CelesTrak GROUP=active TLE（绝不靠单纯克隆 1,000 颗失真外推）；
2. 在 N = 1,000 上对比不同粗筛步长（10s / 20s / 30s / 60s）的网格边长、耗时与命中数；
3. 在多档真实规模（如 N = 500, 1000, 2000, 4000, 8000）上实测 Stage 1–4 逐阶段耗时、
   候选对数、过滤率与峰值内存（RSS）；
4. 用对数线性回归拟合各阶段经验幂律复杂度 t(N) = c * N^α，并外推至 N = 30,000，
   同时对比理论全对全暴力 O(N²·T) 所需时间。
"""

from __future__ import annotations

import json
import logging
import math
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from conjunction.config import ScreeningConfig
from conjunction.filters.apogee_perigee import apogee_perigee_filter
from conjunction.filters.hoots_geometry import hoots_line_of_nodes_filter
from conjunction.filters.smart_sieve import smart_sieve_and_merge
from conjunction.filters.spatial_grid import propagate_and_spatial_grid_filter
from conjunction.tle_loader import download_celestrak_tle, parse_and_filter_tles, stratified_sample

logger = logging.getLogger("benchmark")


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _fit_power_law(ns: list[int], ts: list[float]) -> tuple[float, float]:
    """拟合 t(N) = c * N^alpha（过滤掉极小或零值），返回 (c, alpha)。"""
    pairs = [(float(n), float(t)) for n, t in zip(ns, ts) if n > 0 and t > 1e-5]
    if len(pairs) < 2:
        return (0.0, 1.0)
    log_n = np.log([p[0] for p in pairs])
    log_t = np.log([p[1] for p in pairs])
    alpha, log_c = np.polyfit(log_n, log_t, 1)
    return float(math.exp(log_c)), float(alpha)


def run_benchmark(tle_file: Path | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    if tle_file is None:
        satnogs_path = PROJECT_ROOT / "data" / "satnogs.tle"
        active_path = PROJECT_ROOT / "data" / "active.tle"
        if satnogs_path.exists() and satnogs_path.stat().st_size > 100:
            tle_path = satnogs_path
        elif active_path.exists() and active_path.stat().st_size > 100:
            tle_path = active_path
        else:
            tle_path = download_celestrak_tle(active_path, group="active", force=False)
    else:
        tle_path = tle_file

    logger.info("基准测试使用真实 TLE 文件: %s", tle_path)
    ref_time = datetime.now(timezone.utc)
    base_cfg = ScreeningConfig(duration_hours=24.0, step_seconds=20.0, miss_distance_km=10.0)
    tle_text = tle_path.read_text(encoding="utf-8")
    all_records, stage0_stats = parse_and_filter_tles(tle_text, ref_time, base_cfg)
    n_avail = len(all_records)
    logger.info("真实可用（<=120h 且通过体检）活跃卫星总数: %d", n_avail)

    # 1) 步长权衡实验（N = 1000）
    sample_1k = stratified_sample(all_records, target_count=min(1000, n_avail), seed=42)
    step_comparison = []
    for step_s in [10.0, 20.0, 30.0, 60.0]:
        cfg = ScreeningConfig(duration_hours=24.0, step_seconds=step_s, miss_distance_km=10.0)
        i1, j1, s1 = apogee_perigee_filter(sample_1k, cfg)
        i2, j2, s2 = hoots_line_of_nodes_filter(sample_1k, i1, j1, cfg)
        hits, s3 = propagate_and_spatial_grid_filter(sample_1k, i2, j2, ref_time, cfg)
        windows, s4 = smart_sieve_and_merge(hits, cfg)
        step_comparison.append(
            {
                "step_seconds": step_s,
                "num_steps": s3.num_steps,
                "avg_cell_size_km": round(s3.avg_cell_size_km, 1),
                "raw_neighbor_pair_steps": s3.raw_neighbor_pair_steps,
                "active_pair_hits": s3.active_pair_hits,
                "short_term_windows": s4.short_term_windows,
                "long_term_windows": s4.long_term_windows,
                "prop_s": round(s3.propagation_elapsed_s, 3),
                "hash_s": round(s3.hashing_elapsed_s, 3),
                "sieve_s": round(s4.elapsed_s, 3),
                "total_coarse_s": round(s1.elapsed_s + s2.elapsed_s + s3.total_elapsed_s + s4.elapsed_s, 3),
            }
        )

    # 2) 多规模真实目录扩展基准（step = 20s, 24h）
    candidate_scales = [250, 500, 750, 1000, 2000, 4000, 6000]
    scales = [s for s in candidate_scales if s <= n_avail]
    if n_avail not in scales:
        scales.append(n_avail)
    scales = sorted(set(scales))

    scale_results = []
    for n_target in scales:
        subset = stratified_sample(all_records, target_count=n_target, seed=42)
        t0 = time.perf_counter()
        i1, j1, s1 = apogee_perigee_filter(subset, base_cfg)
        i2, j2, s2 = hoots_line_of_nodes_filter(subset, i1, j1, base_cfg)
        hits, s3 = propagate_and_spatial_grid_filter(subset, i2, j2, ref_time, base_cfg)
        _windows, s4 = smart_sieve_and_merge(hits, base_cfg)
        total_coarse = time.perf_counter() - t0
        rss_mb = _peak_rss_mb()

        scale_results.append(
            {
                "n": len(subset),
                "total_pairs": s1.total_possible_pairs,
                "s1_pairs": s1.surviving_pairs,
                "s1_filter_pct": round(s1.filtered_ratio * 100.0, 2),
                "s1_s": round(s1.elapsed_s, 4),
                "s2_pairs": s2.surviving_pairs,
                "s2_filter_pct": round(s2.filtered_ratio * 100.0, 2),
                "s2_s": round(s2.elapsed_s, 4),
                "s3_active_sats": s3.active_satellites,
                "s3_prop_s": round(s3.propagation_elapsed_s, 4),
                "s3_hash_s": round(s3.hashing_elapsed_s, 4),
                "s3_hits": s3.active_pair_hits,
                "s4_s": round(s4.elapsed_s, 4),
                "s4_windows": s4.merged_windows,
                "total_coarse_s": round(total_coarse, 4),
                "peak_rss_mb": round(rss_mb, 1),
            }
        )

    # 3) 拟合各阶段幂律外推至 N = 30,000（按最近较大的实测点区间外推更稳健）
    ns = [r["n"] for r in scale_results]
    fits = {}
    extrap_30k = {}
    for key in ["s1_s", "s2_s", "s3_prop_s", "s3_hash_s", "s4_s", "total_coarse_s"]:
        c, alpha = _fit_power_law(ns, [r[key] for r in scale_results])
        pred_30k = c * (30_000.0 ** alpha)
        fits[key] = {"c": c, "alpha": round(alpha, 3), "pred_30k_s": round(pred_30k, 1)}
        extrap_30k[key] = round(pred_30k, 1)

    # 同时给出分阶段求和的 30,000 估计，避免直接外推混合斜率失真
    sum_pred_30k_s = (
        extrap_30k["s1_s"]
        + extrap_30k["s2_s"]
        + extrap_30k["s3_prop_s"]
        + extrap_30k["s3_hash_s"]
        + extrap_30k["s4_s"]
    )
    # 若 30k 为密集 debris + mega-constellation 目录，Stage 2 候选对矩阵在单机内存中需分块估算
    s1_pairs_30k = int(round((scale_results[-1]["s1_pairs"] / scale_results[-1]["total_pairs"]) * (30_000 * 29_999 // 2)))
    s2_pairs_30k = int(round((scale_results[-1]["s2_pairs"] / scale_results[-1]["total_pairs"]) * (30_000 * 29_999 // 2)))

    result = {
        "reference_time_utc": ref_time.isoformat(),
        "available_valid_tles": n_avail,
        "stage0": stage0_stats.to_dict(),
        "step_comparison_n1000": step_comparison,
        "scale_results_step20s": scale_results,
        "power_law_fits": fits,
        "extrapolation_30k_single_core_step20s": {
            "stage_sum_estimate_s": round(sum_pred_30k_s, 1),
            "stage_sum_estimate_min": round(sum_pred_30k_s / 60.0, 2),
            "direct_total_fit_s": extrap_30k["total_coarse_s"],
            "estimated_s1_pairs": s1_pairs_30k,
            "estimated_s2_pairs": s2_pairs_30k,
            "estimated_s2_keyset_ram_gb_approx": round(s2_pairs_30k * 80 / (1024**3), 2),
            "note": (
                "按真实 CelesTrak active 分布单核纯 Python 空间哈希外推（step=20s, 24h）。"
                "注意：当 Stage 2 存活对数达数亿级时，Python set[int] 存储 allowed_key_set 会触发显著内存压力，"
                "生产级 3 万目标应采用 README 后续扩展建议中的分块/位图/壳层分桶+多进程优化。"
            ),
        },
    }

    out_path = PROJECT_ROOT / "outputs" / "benchmark_scaling.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("基准测试完成，已保存至 %s", out_path)
    return result


if __name__ == "__main__":
    data = run_benchmark()
    print(json.dumps(data["extrapolation_30k_single_core_step20s"], ensure_ascii=False, indent=2))
