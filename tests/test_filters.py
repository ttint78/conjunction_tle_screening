"""Stage 1–4 粗筛过滤器单元测试（含防漏检暴力对照验证）。"""

from datetime import datetime, timezone

import numpy as np
from sgp4.api import jday

from conjunction.config import ScreeningConfig
from conjunction.filters.apogee_perigee import apogee_perigee_filter
from conjunction.filters.hoots_geometry import hoots_line_of_nodes_filter
from conjunction.filters.smart_sieve import smart_sieve_and_merge
from conjunction.filters.spatial_grid import propagate_and_spatial_grid_filter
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


def test_apogee_perigee_filters_disjoint_shells_and_keeps_overlapping():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    # 约 400km LEO、550km LEO、GEO
    text = "\n".join(
        [
            _tle(10001, "LEO400", ref, 51.6, 0.0, 0.0005, 0.0, 0.0, 15.55),
            _tle(10002, "LEO400B", ref, 51.6, 90.0, 0.0005, 0.0, 0.0, 15.55),
            _tle(10003, "GEO1", ref, 0.1, 0.0, 0.0002, 0.0, 0.0, 1.0027),
        ]
    )
    recs, _ = parse_and_filter_tles(text, ref, ScreeningConfig())
    i_arr, j_arr, stats = apogee_perigee_filter(recs, ScreeningConfig())
    pairs = set(zip(i_arr.tolist(), j_arr.tolist()))
    assert pairs == {(0, 1)}
    assert stats.total_possible_pairs == 3
    assert stats.surviving_pairs == 1


def test_hoots_filters_crossed_eccentric_orbits_and_bypasses_coplanar_and_heo():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    # Sat 0 & 1: 正交极轨、中等偏心率，交线位于极点附近，一个近地点在北极(argp=90)、一个远地点在北极(argp=270)
    # 高度包络完全重叠，但交线处半径差数百公里 -> 应被 Hoots 剔除！
    s0 = _tle(10001, "POLAR_A", ref, 90.0, 0.0, 0.10, 90.0, 0.0, 12.5)
    s1 = _tle(10002, "POLAR_B", ref, 90.0, 90.0, 0.10, 270.0, 0.0, 12.5)
    # Sat 2: 与 Sat 0 近共面 (i=90.2, raan=0.1) -> 必须放行！
    s2 = _tle(10003, "COPLANAR", ref, 90.2, 0.1, 0.10, 270.0, 0.0, 12.5)
    # Sat 3: 高偏心 HEO (e=0.72) -> 必须放行！
    s3 = _tle(10004, "HEO_BIG", ref, 63.4, 45.0, 0.72, 270.0, 0.0, 2.0)

    recs, _ = parse_and_filter_tles("\n".join([s0, s1, s2, s3]), ref, ScreeningConfig())
    i_ap, j_ap, _ = apogee_perigee_filter(recs, ScreeningConfig())
    i_h, j_h, h_stats = hoots_line_of_nodes_filter(recs, i_ap, j_ap, ScreeningConfig())
    kept = set(zip(i_h.tolist(), j_h.tolist()))

    assert (0, 1) not in kept
    assert (0, 2) in kept
    assert (0, 3) in kept
    assert h_stats.eliminated_by_geometry >= 1
    assert h_stats.bypassed_coplanar >= 1
    assert h_stats.bypassed_high_ecc >= 1


def test_zero_miss_against_bruteforce_polar_crossing_and_heo_speed():
    """与密集暴力全对全对照，确保 Stage 1–4 不会漏掉真实交会（含反向极轨与高速 HEO）。"""
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    blocks = [
        # 在北极点同时经过的垂直极轨双星（t=0 时都在 argp+M=90°）
        _tle(20001, "CROSS_A", ref, 90.0, 0.0, 0.0001, 0.0, 90.0, 15.0),
        _tle(20002, "CROSS_B", ref, 90.0, 90.0, 0.0001, 0.0, 90.0, 15.0),
        # 迎面反向赤道/低倾角近似交会
        _tle(20003, "HEADON_A", ref, 53.0, 0.0, 0.0002, 0.0, 0.0, 15.1),
        _tle(20004, "HEADON_B", ref, 53.0, 180.0, 0.0002, 0.0, 180.0, 15.1),
        # 高偏心率 HEO，近地点恰好接近 500km 处
        _tle(20005, "HEO_PASS", ref, 63.4, 0.0, 0.72, 270.0, 0.0, 2.0),
    ]
    # 再加入 15 颗随机散布的 LEO/MEO 干扰星
    rng = np.random.default_rng(7)
    for k in range(15):
        blocks.append(
            _tle(
                20100 + k,
                f"BG_{k}",
                ref,
                float(rng.uniform(30.0, 98.0)),
                float(rng.uniform(0.0, 360.0)),
                float(rng.uniform(0.0001, 0.02)),
                float(rng.uniform(0.0, 360.0)),
                float(rng.uniform(0.0, 360.0)),
                float(rng.uniform(12.0, 15.4)),
            )
        )

    cfg = ScreeningConfig(duration_hours=3.0, step_seconds=20.0, miss_distance_km=10.0)
    recs, _ = parse_and_filter_tles("\n".join(blocks), ref, cfg)

    # 暴力 2 秒步长查找所有距离 <= 10 km 的真实卫星对
    jd0, fr0 = jday(ref.year, ref.month, ref.day, ref.hour, ref.minute, ref.second)
    t_dense = np.arange(0.0, cfg.duration_hours * 3600.0 + 1.0, 2.0)
    jd_arr = np.full(t_dense.size, jd0)
    fr_arr = fr0 + t_dense / 86400.0
    pos = np.zeros((len(recs), t_dense.size, 3), dtype=np.float64)
    for idx, rec in enumerate(recs):
        errs, r, _v = rec.satrec.sgp4_array(jd_arr, fr_arr)
        assert np.all(errs == 0)
        pos[idx] = r

    true_pairs = set()
    for a in range(len(recs)):
        for b in range(a + 1, len(recs)):
            dmin = float(np.min(np.linalg.norm(pos[a] - pos[b], axis=1)))
            if dmin <= cfg.miss_distance_km:
                true_pairs.add((a, b))

    # 确保至少捕捉到了我们设计的极轨交会 (0, 1)
    assert (0, 1) in true_pairs

    # 跑完整 Stage 1–4
    i1, j1, _ = apogee_perigee_filter(recs, cfg)
    i2, j2, _ = hoots_line_of_nodes_filter(recs, i1, j1, cfg)
    hits, g_stats = propagate_and_spatial_grid_filter(recs, i2, j2, ref, cfg)
    windows, _ = smart_sieve_and_merge(hits, cfg)
    detected_pairs = {(w.global_i, w.global_j) for w in windows}

    assert g_stats.max_vrel_km_s > 19.0  # HEO 高速近地点自动把动态 v_rel_max 拉高
    assert true_pairs.issubset(detected_pairs)


def test_smart_sieve_flags_long_term_formation_pair():
    """两颗几乎完全重合的编队卫星应被合并并标记 long_term=True。"""
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    s0 = _tle(30001, "FORM_A", ref, 51.6, 10.0, 0.0003, 0.0, 0.0, 15.5)
    # 平近点角仅差 0.01°（约 1.2 km 伴飞）
    s1 = _tle(30002, "FORM_B", ref, 51.6, 10.0, 0.0003, 0.0, 0.01, 15.5)
    cfg = ScreeningConfig(duration_hours=1.0, step_seconds=20.0, max_short_term_window_s=600.0)
    recs, _ = parse_and_filter_tles("\n".join([s0, s1]), ref, cfg)
    i1, j1, _ = apogee_perigee_filter(recs, cfg)
    i2, j2, _ = hoots_line_of_nodes_filter(recs, i1, j1, cfg)
    hits, _ = propagate_and_spatial_grid_filter(recs, i2, j2, ref, cfg)
    windows, s_stats = smart_sieve_and_merge(hits, cfg)
    assert len(windows) == 1
    assert windows[0].long_term is True
    assert s_stats.long_term_windows == 1
