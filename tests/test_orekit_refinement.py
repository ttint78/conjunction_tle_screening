"""Stage 5 Orekit 精算引擎单元测试（合成极轨精确交会 + 低相对速度防护）。"""

from datetime import datetime, timezone

from conjunction.config import ScreeningConfig
from conjunction.filters.smart_sieve import CandidateWindow
from conjunction.orekit_engine import refine_candidates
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


def test_orekit_refines_exact_polar_crossing():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    # 两颗垂直极轨在 t = 1/4 周期（约 1440s）后同时到达北极点（argp+M=90°）
    s0 = _tle(40001, "POLAR_1", ref, 90.0, 0.0, 0.0001, 0.0, 0.0, 15.0)
    s1 = _tle(40002, "POLAR_2", ref, 90.0, 90.0, 0.0001, 0.0, 0.0, 15.0)
    cfg = ScreeningConfig(duration_hours=2.0, miss_distance_km=10.0)
    recs, _ = parse_and_filter_tles("\n".join([s0, s1]), ref, cfg)

    expected_tca_s = 86400.0 / 15.0 / 4.0  # 1440.0 s
    cand = CandidateWindow(
        global_i=0,
        global_j=1,
        t_start_s=expected_tca_s - 60.0,
        t_end_s=expected_tca_s + 60.0,
        raw_duration_s=20.0,
        coarse_dmin_km=0.5,
        coarse_tca_s=expected_tca_s,
        hit_steps=2,
        long_term=False,
    )
    events, stats = refine_candidates(recs, [cand], ref, cfg)
    assert len(events) == 1
    ev = events[0]
    assert stats.short_term_events == 1
    assert ev.encounter_type == "SHORT_TERM"
    assert abs(ev.tca_offset_s - expected_tca_s) < 2.0
    assert ev.miss_distance_km < 1.0
    assert ev.relative_speed_km_s > 10.0
    assert ev.pc_alfano_2005 is not None
    assert ev.pc_max_alfriend_1999 is not None
    assert 0.0 <= ev.pc_alfano_2005 <= ev.pc_max_alfriend_1999 <= 1.0


def test_orekit_guards_low_vrel_non_short_term_encounter():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    s0 = _tle(40011, "DOCK_A", ref, 51.6, 10.0, 0.0003, 0.0, 0.0, 15.5)
    s1 = _tle(40012, "DOCK_B", ref, 51.6, 10.0, 0.0003, 0.0, 0.01, 15.5)
    cfg = ScreeningConfig(min_short_term_vrel_km_s=0.1)
    recs, _ = parse_and_filter_tles("\n".join([s0, s1]), ref, cfg)

    cand = CandidateWindow(
        global_i=0,
        global_j=1,
        t_start_s=0.0,
        t_end_s=120.0,
        raw_duration_s=120.0,
        coarse_dmin_km=1.2,
        coarse_tca_s=60.0,
        hit_steps=7,
        long_term=False,
    )
    events, stats = refine_candidates(recs, [cand], ref, cfg)
    assert len(events) == 1
    ev = events[0]
    assert ev.encounter_type == "NON_SHORT_TERM"
    assert ev.pc_alfano_2005 is None
    assert ev.pc_max_alfriend_1999 is None
    assert stats.non_short_term_events == 1
