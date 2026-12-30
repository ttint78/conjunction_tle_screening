"""Stage 0 (tle_loader) 单元测试。"""

from datetime import datetime, timedelta, timezone

from conjunction.config import ScreeningConfig
from conjunction.tle_loader import (
    compute_tle_checksum,
    parse_and_filter_tles,
    parse_tle_epoch_utc,
    stratified_sample,
)


def _fix_checksum(line_68: str) -> str:
    """补齐 TLE 第 69 位模 10 校验和。"""
    assert len(line_68) == 68
    return f"{line_68}{compute_tle_checksum(line_68)}"


def _make_tle(
    norad_id: int,
    name: str,
    epoch: datetime,
    incl_deg: float = 53.0,
    raan_deg: float = 120.0,
    ecc: float = 0.001,
    argp_deg: float = 90.0,
    ma_deg: float = 45.0,
    mean_motion: float = 15.0,
) -> str:
    """构造语法与校验和均合法的 3 行 TLE（仅用于单元测试）。"""
    yy = epoch.year % 100
    doy = (epoch - datetime(epoch.year, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 1.0
    ecc_str = f"{int(round(ecc * 1e7)):07d}"
    l1_body = (
        f"1 {norad_id:05d}U 24001A   {yy:02d}{doy:012.8f}  .00001000  00000-0  10000-3 0  999"
    )
    l2_body = (
        f"2 {norad_id:05d} {incl_deg:8.4f} {raan_deg:8.4f} {ecc_str} "
        f"{argp_deg:8.4f} {ma_deg:8.4f} {mean_motion:11.8f}00001"
    )
    return "\n".join([name, _fix_checksum(l1_body), _fix_checksum(l2_body)])


def test_parse_epoch_and_valid_tle():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    epoch = ref - timedelta(hours=12)
    text = _make_tle(90001, "VALID SAT", epoch)
    parsed_epoch = parse_tle_epoch_utc(text.splitlines()[1])
    assert abs((parsed_epoch - epoch).total_seconds()) < 1.0

    recs, stats = parse_and_filter_tles(text, ref, ScreeningConfig())
    assert stats.total_raw == 1
    assert stats.kept == 1
    assert stats.stale_epoch == 0
    assert recs[0].norad_id == 90001
    assert abs(recs[0].age_hours - 12.0) < 0.01


def test_stage0_rejects_stale_old_and_future_over_120h():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    fresh = _make_tle(10001, "FRESH", ref - timedelta(hours=119.5))
    too_old = _make_tle(10002, "TOO OLD", ref - timedelta(hours=120.5))
    too_future = _make_tle(10003, "TOO FUTURE", ref + timedelta(hours=130.0))

    recs, stats = parse_and_filter_tles(
        "\n".join([fresh, too_old, too_future]), ref, ScreeningConfig(max_tle_age_hours=120.0)
    )
    assert stats.total_raw == 3
    assert stats.kept == 1
    assert stats.stale_epoch == 2
    assert len(stats.stale_examples) == 2
    assert [r.norad_id for r in recs] == [10001]


def test_stage0_rejects_checksum_eccentricity_low_perigee_and_dedupes():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    good = _make_tle(20001, "GOOD OLDER", ref - timedelta(hours=20))
    good_newer = _make_tle(20001, "GOOD NEWER", ref - timedelta(hours=2))
    bad_ecc = _make_tle(20002, "BAD ECC", ref, ecc=0.995, mean_motion=1.0)
    # 约 18.0 rev/day 的近圆轨高度低于 0 km，近地点 < 120 km
    low_perigee = _make_tle(20003, "LOW PERIGEE", ref, ecc=0.001, mean_motion=17.0)
    bad_cksum_lines = _make_tle(20004, "BAD CKSUM", ref).splitlines()
    bad_cksum_lines[1] = bad_cksum_lines[1][:-1] + str((int(bad_cksum_lines[1][-1]) + 1) % 10)
    bad_cksum = "\n".join(bad_cksum_lines)

    recs, stats = parse_and_filter_tles(
        "\n".join([good, good_newer, bad_ecc, low_perigee, bad_cksum]),
        ref,
        ScreeningConfig(),
    )
    assert stats.total_raw == 5
    assert stats.kept == 1
    assert stats.duplicate_norad == 1
    assert stats.high_eccentricity == 1
    assert stats.low_perigee == 1
    assert stats.malformed_or_checksum == 1
    assert recs[0].name == "GOOD NEWER"


def test_stratified_sample_preserves_minor_regimes():
    ref = datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc)
    blocks = []
    # 20 颗 LEO_LOW
    for i in range(20):
        blocks.append(_make_tle(30000 + i, f"LEO{i}", ref, mean_motion=15.1))
    # 2 颗 GEO
    for i in range(2):
        blocks.append(_make_tle(40000 + i, f"GEO{i}", ref, ecc=0.0002, mean_motion=1.0027))
    # 2 颗 HEO
    for i in range(2):
        blocks.append(_make_tle(50000 + i, f"HEO{i}", ref, ecc=0.72, mean_motion=2.0))

    recs, _ = parse_and_filter_tles("\n".join(blocks), ref, ScreeningConfig())
    sampled = stratified_sample(recs, target_count=10, seed=42)
    assert len(sampled) == 10
    regimes = {r.regime for r in sampled}
    assert "GEO" in regimes
    assert "HEO" in regimes
    assert "LEO_LOW" in regimes
