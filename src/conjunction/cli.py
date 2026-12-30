"""命令行入口：支持 All-vs-All 与 --primary One-vs-All 模式。"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import ScreeningConfig
from .pipeline import run_screening
from .tle_loader import download_celestrak_tle, parse_and_filter_tles, stratified_sample

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="基于 TLE 多级粗筛 + Orekit 精算的卫星碰撞预警原型"
    )
    parser.add_argument(
        "--tle-file",
        type=Path,
        default=_PROJECT_ROOT / "data" / "active.tle",
        help="本地 TLE 文件路径（默认 data/active.tle）",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="若缓存不存在则从 CelesTrak 下载最新 TLE（可配合 --force-download 强制刷新）",
    )
    parser.add_argument("--force-download", action="store_true", help="强制重新下载最新 TLE")
    parser.add_argument("--group", type=str, default="active", help="CelesTrak 分组名（默认 active）")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="分层抽样卫星数量（0 表示使用全部有效 TLE，默认 1000）",
    )
    parser.add_argument("--seed", type=int, default=42, help="分层抽样随机种子")
    parser.add_argument("--duration-hours", type=float, default=24.0, help="预报窗口时长 [h]")
    parser.add_argument("--step-seconds", type=float, default=20.0, help="粗筛时间步长 [s]")
    parser.add_argument("--threshold-km", type=float, default=10.0, help="筛查最小距离阈值 [km]")
    parser.add_argument("--radius-m", type=float, default=20.0, help="组合硬球半径 HBR [m]")
    parser.add_argument("--max-age-hours", type=float, default=120.0, help="TLE 最大允许历元年龄 [h]")
    parser.add_argument(
        "--primary",
        type=int,
        nargs="+",
        default=None,
        help="可选：指定一颗或多颗主星 NORAD ID 进入 One-vs-All 模式",
    )
    parser.add_argument(
        "--reference-time",
        type=str,
        default=None,
        help="可选：参考起始 UTC 时间（ISO8601，默认当前 UTC 时间）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PROJECT_ROOT / "outputs",
        help="输出 JSON/CSV 报告目录（默认 outputs/）",
    )
    parser.add_argument("--disable-hoots", action="store_true", help="关闭 Stage 2 Hoots 几何筛（对比用）")
    parser.add_argument("--disable-smart-sieve", action="store_true", help="关闭 Stage 4 Smart Sieve（对比用）")
    parser.add_argument("--top-k", type=int, default=15, help="控制台展示 Top K 短期交会事件")
    parser.add_argument("--log-level", type=str, default="INFO", help="日志级别（INFO/DEBUG/WARNING）")
    return parser


def _parse_reference_time(raw: Optional[str]) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    normalized = raw.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )

    tle_path: Path = args.tle_file
    if args.download or args.force_download or not tle_path.exists():
        download_celestrak_tle(tle_path, group=args.group, force=args.force_download)

    ref_time = _parse_reference_time(args.reference_time)
    config = ScreeningConfig(
        duration_hours=args.duration_hours,
        step_seconds=args.step_seconds,
        miss_distance_km=args.threshold_km,
        combined_radius_m=args.radius_m,
        max_tle_age_hours=args.max_age_hours,
        enable_hoots=not args.disable_hoots,
        enable_smart_sieve=not args.disable_smart_sieve,
    )

    tle_text = tle_path.read_text(encoding="utf-8")
    all_records, stage0_stats = parse_and_filter_tles(tle_text, ref_time, config)

    if args.sample_size and args.sample_size > 0 and args.sample_size < len(all_records):
        selected = stratified_sample(all_records, target_count=args.sample_size, seed=args.seed)
        # 确保 One-vs-All 指定主星始终在抽样集合内
        if args.primary:
            selected_ids = {r.norad_id for r in selected}
            by_id = {r.norad_id: r for r in all_records}
            for nid in args.primary:
                if nid in by_id and nid not in selected_ids:
                    selected.append(by_id[nid])
            selected.sort(key=lambda r: r.norad_id)
    else:
        selected = all_records

    report = run_screening(
        records=selected,
        reference_time_utc=ref_time,
        config=config,
        stage0_stats=stage0_stats,
        primary_norad_ids=args.primary,
    )

    json_path = report.save_json(args.output_dir / "screening_report.json")
    csv_path = report.save_csv(args.output_dir / "screening_events.csv")

    print(report.format_summary(top_k=args.top_k))
    print(f"JSON 报告已保存: {json_path}")
    print(f"CSV  报告已保存: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
