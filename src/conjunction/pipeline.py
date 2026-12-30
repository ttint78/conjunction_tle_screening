"""全流程编排模块（串联 Stage 0–5 并生成统计报告与 JSON/CSV 输出）。"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import ScreeningConfig
from .filters.apogee_perigee import ApogeePerigeeStats, apogee_perigee_filter
from .filters.hoots_geometry import HootsStats, hoots_line_of_nodes_filter
from .filters.smart_sieve import SieveStats, smart_sieve_and_merge
from .filters.spatial_grid import GridStats, propagate_and_spatial_grid_filter
from .orekit_engine import ConjunctionEvent, RefinementStats, refine_candidates
from .tle_loader import SatelliteRecord, Stage0Stats

NASA_TLE_DISCLAIMER = (
    "声明（参考 NASA-SP-20205011318 Rev 2, Vol 2 Appendix E & M）："
    "TLE/SGP4 不含误差协方差矩阵（LEO >500 km 历元至 72h 典型误差约 600 m–3 km）。"
    "本报告中的 Pc 与 Pc_max 基于假设的经验 RTN 协方差模型计算，仅用于粗筛教学、态势感知"
    "与算法验证，绝不可直接作为真实航天器机动规避决策依据。"
)


@dataclass
class ScreeningReport:
    """一次完整碰撞预警筛查运行的汇总报告。"""

    reference_time_utc: str
    mode: str                                 # "ALL_VS_ALL" 或 "ONE_VS_ALL"
    primary_norad_ids: list[int]
    regime_counts: dict[str, int]
    config: dict
    stage0: Optional[Stage0Stats]
    stage1: ApogeePerigeeStats
    stage2: HootsStats
    stage3: GridStats
    stage4: SieveStats
    stage5: RefinementStats
    total_coarse_elapsed_s: float
    total_elapsed_s: float
    events: list[ConjunctionEvent]

    def to_dict(self) -> dict:
        return {
            "disclaimer": NASA_TLE_DISCLAIMER,
            "reference_time_utc": self.reference_time_utc,
            "mode": self.mode,
            "primary_norad_ids": self.primary_norad_ids,
            "regime_counts": self.regime_counts,
            "config": self.config,
            "stage0": self.stage0.to_dict() if self.stage0 is not None else None,
            "stage1_apogee_perigee": self.stage1.to_dict(),
            "stage2_hoots": self.stage2.to_dict(),
            "stage3_spatial_grid": self.stage3.to_dict(),
            "stage4_smart_sieve": self.stage4.to_dict(),
            "stage5_orekit": self.stage5.to_dict(),
            "total_coarse_elapsed_s": round(self.total_coarse_elapsed_s, 4),
            "total_elapsed_s": round(self.total_elapsed_s, 4),
            "events": [e.to_dict() for e in self.events],
        }

    def save_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def save_csv(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "primary_norad",
            "primary_name",
            "secondary_norad",
            "secondary_name",
            "primary_regime",
            "secondary_regime",
            "tca_utc",
            "tca_offset_s",
            "miss_distance_km",
            "miss_distance_m",
            "relative_speed_km_s",
            "rtn_r_m",
            "rtn_t_m",
            "rtn_n_m",
            "encounter_type",
            "nasa_risk_level",
            "in_dilution_region",
            "hbr_exceeds_4sigmax",
            "pc_alfano_2005",
            "pc_max_alfriend_1999",
            "pc_numeric_check",
            "pc_max_analytic_check",
            "b_miss_m",
            "sigma_x_m",
            "sigma_y_m",
            "mahalanobis_dist",
            "combined_radius_m",
            "window_duration_s",
            "within_threshold",
        ]
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for ev in self.events:
                row = ev.to_dict()
                writer.writerow({k: row.get(k) for k in fieldnames})
        return path

    def format_summary(self, top_k: int = 15) -> str:
        """生成面向控制台阅读的中文漏斗统计与 Top 交会表。"""
        lines: list[str] = []
        lines.append("=" * 96)
        lines.append(f"TLE 多级碰撞预警筛查报告 | 模式: {self.mode} | 参考时刻: {self.reference_time_utc}")
        lines.append(NASA_TLE_DISCLAIMER)
        lines.append("-" * 96)

        if self.stage0 is not None:
            s0 = self.stage0
            lines.append(
                f"[Stage 0 预处理] 原始={s0.total_raw} → 有效保留={s0.kept} | "
                f"格式/校验和错误={s0.malformed_or_checksum} | "
                f"超龄(|Δt|>{s0.max_tle_age_hours:.0f}h)={s0.stale_epoch} | "
                f"高偏心={s0.high_eccentricity} | 低近地点={s0.low_perigee} | "
                f"SGP4异常={s0.sgp4_init_error} | 重复NORAD={s0.duplicate_norad}"
            )
            if s0.stale_epoch > 0 and s0.stale_examples:
                ex = ", ".join(f"{e['norad_id']}({e['age_hours']:+.1f}h)" for e in s0.stale_examples[:5])
                lines.append(f"  ↳ 超龄 TLE 剔除样例（共 {s0.stale_epoch} 颗）: {ex}")

        lines.append(f"轨道区域分布: {self.regime_counts}")
        lines.append("-" * 96)
        lines.append("漏斗过滤统计：")
        lines.append(
            f"  Stage 1 近远地点筛 : {self.stage1.total_possible_pairs:>10,d} → {self.stage1.surviving_pairs:>10,d} "
            f"(过滤 {self.stage1.filtered_ratio*100:6.2f}%)  耗时 {self.stage1.elapsed_s:.3f}s"
        )
        lines.append(
            f"  Stage 2 Hoots 几何 : {self.stage2.input_pairs:>10,d} → {self.stage2.surviving_pairs:>10,d} "
            f"(过滤 {self.stage2.filtered_ratio*100:6.2f}%, 共面放行={self.stage2.bypassed_coplanar}, "
            f"高偏心放行={self.stage2.bypassed_high_ecc})  耗时 {self.stage2.elapsed_s:.3f}s"
        )
        lines.append(
            f"  Stage 3 时空网格   : 活跃星={self.stage3.active_satellites:,d}, 步数={self.stage3.num_steps:,d} "
            f"(Δt={self.stage3.step_seconds:.0f}s, 均边长={self.stage3.avg_cell_size_km:.1f}km, "
            f"最大v_rel={self.stage3.max_vrel_km_s:.2f}km/s) → 命中步={self.stage3.active_pair_hits:,d}  "
            f"耗时 {self.stage3.total_elapsed_s:.3f}s (推演 {self.stage3.propagation_elapsed_s:.3f}s + 哈希 {self.stage3.hashing_elapsed_s:.3f}s)"
        )
        lines.append(
            f"  Stage 4 SmartSieve : {self.stage4.input_hit_steps:>10,d} → {self.stage4.surviving_hit_steps:>10,d} 步 "
            f"(过滤 {self.stage4.filtered_ratio*100:6.2f}%) → 合并窗口={self.stage4.merged_windows:,d} "
            f"(短期={self.stage4.short_term_windows}, 长时伴飞={self.stage4.long_term_windows})  耗时 {self.stage4.elapsed_s:.3f}s"
        )
        lines.append(
            f"  Stage 5 Orekit精算 : {self.stage5.input_windows:>10,d} 窗 → 短期={self.stage5.short_term_events} "
            f"(阈值内={self.stage5.within_threshold_short_term}), 非短期={self.stage5.non_short_term_events} "
            f"(阈值内={self.stage5.within_threshold_non_short_term})  耗时 {self.stage5.elapsed_s:.3f}s"
        )
        lines.append(f"  总粗筛耗时(S1–S4)={self.total_coarse_elapsed_s:.3f}s | 全流程总耗时={self.total_elapsed_s:.3f}s")
        lines.append("-" * 96)

        short_within = [e for e in self.events if e.encounter_type == "SHORT_TERM" and e.within_threshold]
        non_short_within = [e for e in self.events if e.encounter_type == "NON_SHORT_TERM" and e.within_threshold]
        lines.append(
            f"阈值内短期交会 Top {min(top_k, len(short_within))}（共 {len(short_within)} 次；"
            f"另有 {len(non_short_within)} 次非短期伴飞/低相对速度事件已单独归类）："
        )
        if short_within:
            header = (
                f"{'主星 NORAD':>9} {'副星 NORAD':>9} {'TCA (UTC)':<22} "
                f"{'d_min(km)':>9} {'v_rel':>7} {'Pc(Alfano)':>11} {'Pc_max':>11} {'稀释区':>5} {'等级':<14}"
            )
            lines.append(header)
            lines.append("-" * len(header))
            for ev in short_within[:top_k]:
                tca_short = ev.tca_utc[:19] + "Z"
                dil = "YES" if ev.in_dilution_region else "NO"
                lines.append(
                    f"{ev.primary_norad:>9d} {ev.secondary_norad:>9d} {tca_short:<22} "
                    f"{ev.miss_distance_km:>9.3f} {ev.relative_speed_km_s:>7.2f} "
                    f"{ev.pc_alfano_2005:>11.3e} {ev.pc_max_alfriend_1999:>11.3e} {dil:>5} {ev.nasa_risk_level:<14}"
                )
        else:
            lines.append("  （当前阈值与时间窗内未检出短期交会事件。）")
        lines.append("=" * 96)
        return "\n".join(lines)


def run_screening(
    records: list[SatelliteRecord],
    reference_time_utc: datetime,
    config: ScreeningConfig,
    stage0_stats: Optional[Stage0Stats] = None,
    primary_norad_ids: Optional[list[int]] = None,
    orekit_data_path: Optional[Path] = None,
) -> ScreeningReport:
    """运行 Stage 1–5 完整碰撞筛查与精算流程。"""
    config.validate()
    if reference_time_utc.tzinfo is None:
        reference_time_utc = reference_time_utc.replace(tzinfo=timezone.utc)
    else:
        reference_time_utc = reference_time_utc.astimezone(timezone.utc)

    t_all_start = time.perf_counter()

    primary_indices: Optional[set[int]] = None
    matched_norads: list[int] = []
    if primary_norad_ids:
        id_to_idx = {r.norad_id: idx for idx, r in enumerate(records)}
        primary_indices = set()
        for nid in primary_norad_ids:
            if nid not in id_to_idx:
                raise ValueError(f"指定主星 NORAD ID={nid} 不在 Stage 0 保留的有效卫星列表中")
            primary_indices.add(id_to_idx[nid])
            matched_norads.append(nid)
        mode = "ONE_VS_ALL"
    else:
        mode = "ALL_VS_ALL"

    # Stage 1: Apogee-Perigee
    i1, j1, s1 = apogee_perigee_filter(records, config, primary_indices=primary_indices)
    # Stage 2: Hoots Line-of-Nodes
    i2, j2, s2 = hoots_line_of_nodes_filter(records, i1, j1, config)
    # Stage 3: 3D Spatio-Temporal Grid
    hits, s3 = propagate_and_spatial_grid_filter(records, i2, j2, reference_time_utc, config)
    # Stage 4: Smart Sieve + Window Merge
    windows, s4 = smart_sieve_and_merge(hits, config)
    total_coarse_s = time.perf_counter() - t_all_start

    # Stage 5: Orekit Refinement + Pc / Pc_max
    events, s5 = refine_candidates(
        records,
        windows,
        reference_time_utc,
        config,
        orekit_data_path=orekit_data_path,
    )
    total_s = time.perf_counter() - t_all_start

    regime_counts = dict(sorted(Counter(r.regime for r in records).items()))
    return ScreeningReport(
        reference_time_utc=reference_time_utc.isoformat(),
        mode=mode,
        primary_norad_ids=matched_norads,
        regime_counts=regime_counts,
        config=asdict(config),
        stage0=stage0_stats,
        stage1=s1,
        stage2=s2,
        stage3=s3,
        stage4=s4,
        stage5=s5,
        total_coarse_elapsed_s=total_coarse_s,
        total_elapsed_s=total_s,
        events=events,
    )
