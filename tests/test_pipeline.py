"""全流程 pipeline 单元测试（One-vs-All 一致性与 JSON/CSV 导出）。"""

from datetime import datetime, timezone

from conjunction.config import ScreeningConfig
from conjunction.pipeline import run_screening
from conjunction.tle_loader import compute_tle_checksum, parse_and_filter_tles


def _fix_ck(line_68: str) -> str:
    return f"{line_68}{compute_tle_checksum(line_68)}"


def _tle(
    norad_id: int,
    name: str,
    epoch: datetime,
    incl_deg: float,
    raan_deg: float,
    ecc: float,
    argp_deg: float,
    ma_deg: float,
    mean_motion: float,
) -> str:
    yy = epoch.year % 100
    doy = (epoch - datetime(epoch.year, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 1.0
    ecc_str = f"{int(round(ecc * 1e7)):07d}"
    l1 = f"1 {norad_id:05d}U 24001A   {yy:02d}{doy:012.8f}  .00000000  00000-0  00000-0 0  999"
    l2 = (
        f"2 {norad_id:05d} {incl_deg:8.4f} {raan_deg:8.4f} {ecc_str} "
        f"{argp_deg:8.4f} {ma_deg:8.4f} {mean_motion:11.8f}00001"
    )
    return "\n".join([name, _fix_ck(l1), _fix_ck(l2)])


def test_one_vs_all_matches_all_vs_all_subset_and_exports_reports(tmp_path):
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    text = "\n".join(
        [
            _tle(50001, "PRIM_A", ref, 90.0, 0.0, 0.0001, 0.0, 0.0, 15.0),
            _tle(50002, "SEC_B", ref, 90.0, 90.0, 0.0001, 0.0, 0.0, 15.0),
            _tle(50003, "GEO_FAR", ref, 0.1, 0.0, 0.0002, 0.0, 0.0, 1.0027),
        ]
    )
    cfg = ScreeningConfig(duration_hours=1.0, step_seconds=20.0, miss_distance_km=10.0)
    recs, s0 = parse_and_filter_tles(text, ref, cfg)

    rep_all = run_screening(recs, ref, cfg, stage0_stats=s0)
    rep_one = run_screening(recs, ref, cfg, stage0_stats=s0, primary_norad_ids=[50001])

    assert rep_all.mode == "ALL_VS_ALL"
    assert rep_one.mode == "ONE_VS_ALL"
    assert len(rep_all.events) == 1
    assert len(rep_one.events) == 1
    assert rep_all.events[0].primary_norad == rep_one.events[0].primary_norad
    assert rep_all.events[0].secondary_norad == rep_one.events[0].secondary_norad
    assert abs(rep_all.events[0].miss_distance_km - rep_one.events[0].miss_distance_km) < 1e-9

    jp = rep_all.save_json(tmp_path / "r.json")
    cp = rep_all.save_csv(tmp_path / "r.csv")
    assert jp.exists() and cp.exists()
    summary = rep_all.format_summary()
    assert "NASA-SP-20205011318" in summary
    assert "Stage 0 预处理" in summary
