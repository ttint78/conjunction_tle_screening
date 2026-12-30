"""Stage 0：CelesTrak TLE 下载缓存、解析、有效性预过滤与分层抽样。

本模块负责将原始 3 行（或 2 行）TLE 文本转化为经过严格体检的
``SatelliteRecord`` 列表，并输出完整的 ``Stage0Stats`` 过滤统计。

过滤项：
1. 行格式与模 10 校验和（checksum）错误；
2. 偏心率 e >= max_eccentricity（默认 0.99，剔除抛物/双曲线及极端退化轨道）；
3. 近地点高度 < min_perigee_alt_km（默认 120 km，剔除已再入或即将再入目标）；
4. **历元时间与参考时间之差的绝对值 > max_tle_age_hours（默认 120 小时）**，
   并在日志和报告中明确注明剔除数量与超龄样例；
5. SGP4 初始化/历元处推演报错；
6. 重复 NORAD 编号（保留历元距离参考时间更近的一条）。
"""

from __future__ import annotations

import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import requests
from sgp4.api import Satrec

from .config import EARTH_RADIUS_KM, MU_KM3_S2, SECONDS_PER_DAY, ScreeningConfig

logger = logging.getLogger(__name__)

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"


@dataclass
class SatelliteRecord:
    """经过 Stage 0 预过滤的有效卫星记录。"""

    norad_id: int
    name: str
    line1: str
    line2: str
    satrec: Satrec
    epoch_utc: datetime
    age_hours: float               # reference_time_utc - epoch_utc [小时]（正值表示历元早于参考时间）
    semi_major_axis_km: float      # 平均半长轴 a [km]
    eccentricity: float            # 偏心率 e
    inclination_rad: float         # 轨道倾角 i [rad]
    raan_rad: float                # 升交点赤经 Ω [rad]
    arg_perigee_rad: float         # 近地点幅角 ω [rad]
    mean_anomaly_rad: float        # 平近点角 M [rad]
    mean_motion_rad_s: float       # 平均运动 n [rad/s]
    perigee_radius_km: float       # 近地点地心距 r_p = a(1-e) [km]
    apogee_radius_km: float        # 远地点地心距 r_a = a(1+e) [km]
    perigee_alt_km: float          # 近地点高度 r_p - R_E [km]
    apogee_alt_km: float           # 远地点高度 r_a - R_E [km]
    regime: str                    # 轨道区域分类：LEO_LOW / LEO_MID / LEO_HIGH / MEO / GEO / HEO


@dataclass
class Stage0Stats:
    """Stage 0 解析与预过滤统计结果，用于日志打印与输出报告。"""

    total_raw: int = 0
    kept: int = 0
    malformed_or_checksum: int = 0
    high_eccentricity: int = 0
    low_perigee: int = 0
    stale_epoch: int = 0
    sgp4_init_error: int = 0
    duplicate_norad: int = 0
    max_tle_age_hours: float = 120.0
    stale_examples: list[dict] = field(default_factory=list)  # 保存最多 10 条超龄剔除样例供报告展示

    def to_dict(self) -> dict:
        return {
            "total_raw": self.total_raw,
            "kept": self.kept,
            "malformed_or_checksum": self.malformed_or_checksum,
            "high_eccentricity": self.high_eccentricity,
            "low_perigee": self.low_perigee,
            "stale_epoch": self.stale_epoch,
            "sgp4_init_error": self.sgp4_init_error,
            "duplicate_norad": self.duplicate_norad,
            "max_tle_age_hours": self.max_tle_age_hours,
            "stale_examples": self.stale_examples,
        }


def compute_tle_checksum(line: str) -> int:
    """计算 TLE 单行（前 68 个字符）的模 10 校验和。

    规则：数字按其数值累加，'-' 记为 1，其余字符（字母、空格、'.'、'+'）记为 0，
    最后对 10 取模。
    """
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def verify_tle_line(line: str, expected_line_num: str) -> bool:
    """校验 TLE 行长度、行号以及第 69 列校验和。"""
    if len(line) < 69:
        return False
    if line[0] != expected_line_num:
        return False
    if not line[68].isdigit():
        return False
    return compute_tle_checksum(line) == int(line[68])


def parse_tle_epoch_utc(line1: str) -> datetime:
    """从 TLE 第 1 行第 19–32 列精确解析 UTC 历元时间。

    - 两位年份 YY：按照 NORAD 约定，YY < 57 表示 2000+YY，否则表示 1900+YY；
    - 儒略日小数值：如 364.25 表示该年第 364 天（1 月 1 日为第 1 天）06:00:00 UTC。
    """
    epoch_year_2d = int(line1[18:20])
    year = 2000 + epoch_year_2d if epoch_year_2d < 57 else 1900 + epoch_year_2d
    epoch_day = float(line1[20:32])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=epoch_day - 1.0)


def classify_orbit_regime(perigee_alt_km: float, apogee_alt_km: float, eccentricity: float) -> str:
    """根据近/远地点高度和偏心率对轨道区域粗略分类，用于分层抽样与报告展示。"""
    if eccentricity >= 0.25:
        return "HEO"
    mean_alt = 0.5 * (perigee_alt_km + apogee_alt_km)
    if mean_alt < 600.0:
        return "LEO_LOW"
    if mean_alt < 1200.0:
        return "LEO_MID"
    if mean_alt < 2000.0:
        return "LEO_HIGH"
    if 34_000.0 <= mean_alt <= 38_000.0 and eccentricity < 0.05:
        return "GEO"
    return "MEO"


def download_celestrak_tle(
    cache_path: Path,
    group: str = "active",
    force: bool = False,
    timeout_s: float = 30.0,
) -> Path:
    """从 CelesTrak 下载指定分组的 TLE 并缓存到本地文件。"""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0 and not force:
        logger.info("使用本地缓存的 TLE 文件: %s", cache_path)
        return cache_path

    params = {"GROUP": group, "FORMAT": "tle"}
    headers = {"User-Agent": "conjunction-screening-edu/0.1"}
    logger.info("正在从 CelesTrak 下载 GROUP=%s 最新 TLE ...", group)
    resp = requests.get(CELESTRAK_GP_URL, params=params, headers=headers, timeout=timeout_s)
    if resp.status_code == 403:
        raise RuntimeError(
            f"CelesTrak 拒绝重复下载 GROUP={group}（HTTP 403，数据每 2 小时更新一次）。"
            f"服务端提示: {resp.text.strip()}"
        )
    resp.raise_for_status()
    text = resp.text.strip()
    if not text or "1 " not in text:
        raise RuntimeError(f"CelesTrak 返回内容异常（前 200 字符）: {text[:200]!r}")

    cache_path.write_text(text + "\n", encoding="utf-8")
    logger.info("已保存 TLE 至 %s（%.2f MB）", cache_path, len(text.encode("utf-8")) / (1024 * 1024))
    return cache_path


def _iter_raw_tle_triplets(tle_text: str):
    """从混有 2 行或 3 行格式的 TLE 文本中逐条切分出 (name, line1, line2)。"""
    lines = [ln.rstrip("\r\n") for ln in tle_text.splitlines() if ln.strip()]
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        # 情况 1：标准 3 行格式（名称行 + '1 ' 行 + '2 ' 行）
        if (
            not ln.startswith("1 ")
            and not ln.startswith("2 ")
            and i + 2 < n
            and lines[i + 1].startswith("1 ")
            and lines[i + 2].startswith("2 ")
        ):
            yield ln.strip(), lines[i + 1], lines[i + 2]
            i += 3
        # 情况 2：无名称行的 2 行格式（'1 ' 行 + '2 ' 行）
        elif ln.startswith("1 ") and i + 1 < n and lines[i + 1].startswith("2 "):
            norad_str = ln[2:7].strip()
            yield f"SAT-{norad_str}", ln, lines[i + 1]
            i += 2
        else:
            # 异常孤立行：计为一条畸形记录
            yield ln.strip(), "", ""
            i += 1


def parse_and_filter_tles(
    tle_text: str,
    reference_time_utc: datetime,
    config: ScreeningConfig,
) -> tuple[list[SatelliteRecord], Stage0Stats]:
    """执行 Stage 0：解析 TLE 文本并按有效性规则过滤。"""
    if reference_time_utc.tzinfo is None:
        reference_time_utc = reference_time_utc.replace(tzinfo=timezone.utc)
    else:
        reference_time_utc = reference_time_utc.astimezone(timezone.utc)

    stats = Stage0Stats(max_tle_age_hours=config.max_tle_age_hours)
    by_norad: dict[int, SatelliteRecord] = {}

    for name, line1, line2 in _iter_raw_tle_triplets(tle_text):
        stats.total_raw += 1

        # 1) 基础格式与模 10 校验和检查
        if not verify_tle_line(line1, "1") or not verify_tle_line(line2, "2"):
            stats.malformed_or_checksum += 1
            continue

        try:
            norad_1 = int(line1[2:7])
            norad_2 = int(line2[2:7])
            if norad_1 != norad_2:
                stats.malformed_or_checksum += 1
                continue
            epoch_utc = parse_tle_epoch_utc(line1)
            # 先提取偏心率与平均运动，便于早过滤与分类统计
            ecc = float("0." + line2[26:33].replace(" ", "0"))
            mean_motion_rev_day = float(line2[52:63])
            if mean_motion_rev_day <= 0.0:
                stats.malformed_or_checksum += 1
                continue
        except (ValueError, IndexError):
            stats.malformed_or_checksum += 1
            continue

        # 2) 历元年龄检查：|epoch - reference_time| > max_tle_age_hours（默认 120 h）
        age_hours = (reference_time_utc - epoch_utc).total_seconds() / 3600.0
        if abs(age_hours) > config.max_tle_age_hours:
            stats.stale_epoch += 1
            if len(stats.stale_examples) < 10:
                stats.stale_examples.append(
                    {
                        "norad_id": norad_1,
                        "name": name,
                        "epoch_utc": epoch_utc.isoformat(),
                        "age_hours": round(age_hours, 2),
                    }
                )
            continue

        # 3) 偏心率检查：剔除 e >= max_eccentricity（避免抛物/双曲线及极端退化轨道）
        if not (0.0 <= ecc < config.max_eccentricity):
            stats.high_eccentricity += 1
            continue

        # 由开普勒第三定律计算平均半长轴 a = (mu / n^2)^(1/3)
        n_rad_s = mean_motion_rev_day * (2.0 * math.pi) / SECONDS_PER_DAY
        a_km = (MU_KM3_S2 / (n_rad_s * n_rad_s)) ** (1.0 / 3.0)
        rp_km = a_km * (1.0 - ecc)
        ra_km = a_km * (1.0 + ecc)
        rp_alt_km = rp_km - EARTH_RADIUS_KM
        ra_alt_km = ra_km - EARTH_RADIUS_KM

        # 4) 近地点高度检查：剔除已再入或即将再入目标
        if rp_alt_km < config.min_perigee_alt_km:
            stats.low_perigee += 1
            continue

        # 5) 初始化 sgp4.Satrec 并在历元时刻试推演一次，确保不会在初始化阶段报错
        try:
            satrec = Satrec.twoline2rv(line1, line2)
            err, _r, _v = satrec.sgp4(satrec.jdsatepoch, satrec.jdsatepochF)
            if err != 0:
                stats.sgp4_init_error += 1
                continue
        except Exception:
            stats.sgp4_init_error += 1
            continue

        # 同步检查 sgp4 解析后的偏心率/轨道根数（以弧度存储）
        record = SatelliteRecord(
            norad_id=norad_1,
            name=name,
            line1=line1,
            line2=line2,
            satrec=satrec,
            epoch_utc=epoch_utc,
            age_hours=age_hours,
            semi_major_axis_km=a_km,
            eccentricity=ecc,
            inclination_rad=float(satrec.inclo),
            raan_rad=float(satrec.nodeo),
            arg_perigee_rad=float(satrec.argpo),
            mean_anomaly_rad=float(satrec.mo),
            mean_motion_rad_s=n_rad_s,
            perigee_radius_km=rp_km,
            apogee_radius_km=ra_km,
            perigee_alt_km=rp_alt_km,
            apogee_alt_km=ra_alt_km,
            regime=classify_orbit_regime(rp_alt_km, ra_alt_km, ecc),
        )

        # 6) 重复 NORAD 去重：保留历元距离参考时间更近的一条
        existing = by_norad.get(norad_1)
        if existing is not None:
            stats.duplicate_norad += 1
            if abs(record.age_hours) < abs(existing.age_hours):
                by_norad[norad_1] = record
        else:
            by_norad[norad_1] = record

    kept_records = sorted(by_norad.values(), key=lambda r: r.norad_id)
    stats.kept = len(kept_records)

    logger.info(
        "[Stage 0] 原始 TLE=%d | 保留有效=%d | 格式/校验和错误=%d | 超龄(|Δt|>%.1fh)=%d | "
        "高偏心率(e>=%.2f)=%d | 低近地点(<%.0fkm)=%d | SGP4异常=%d | 重复NORAD=%d",
        stats.total_raw,
        stats.kept,
        stats.malformed_or_checksum,
        stats.max_tle_age_hours,
        stats.stale_epoch,
        config.max_eccentricity,
        stats.high_eccentricity,
        config.min_perigee_alt_km,
        stats.low_perigee,
        stats.sgp4_init_error,
        stats.duplicate_norad,
    )
    if stats.stale_epoch > 0:
        preview = ", ".join(
            f"{ex['norad_id']}({ex['age_hours']:+.1f}h)" for ex in stats.stale_examples[:5]
        )
        logger.warning(
            "[Stage 0] 已剔除 %d 颗历元时间与当前参考时间差超过 %.1f 小时的 TLE（样例: %s）",
            stats.stale_epoch,
            stats.max_tle_age_hours,
            preview,
        )

    return kept_records, stats


def stratified_sample(
    records: list[SatelliteRecord],
    target_count: int = 1000,
    seed: int = 42,
) -> list[SatelliteRecord]:
    """按轨道区域分层比例抽样（保证少数轨道域如 MEO/GEO/HEO 也有代表样本）。"""
    if target_count <= 0 or target_count >= len(records):
        return list(records)

    rng = random.Random(seed)
    groups: dict[str, list[SatelliteRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.regime].append(rec)

    total = len(records)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0

    for regime, items in sorted(groups.items()):
        exact = target_count * len(items) / total
        q = int(math.floor(exact))
        # 对于样本量足够且非空的少数轨道域，至少保证 1 颗（只要 target_count 够大）
        if q == 0 and len(items) > 0 and target_count >= len(groups):
            q = 1
        q = min(q, len(items))
        quotas[regime] = q
        allocated += q
        remainders.append((exact - math.floor(exact), regime))

    # 补足或回调到精确 target_count
    remainders.sort(reverse=True)
    idx = 0
    while allocated < target_count and idx < len(remainders) * 10:
        regime = remainders[idx % len(remainders)][1]
        if quotas[regime] < len(groups[regime]):
            quotas[regime] += 1
            allocated += 1
        idx += 1

    while allocated > target_count:
        # 从配额最大的组依次减 1
        largest = max(quotas.items(), key=lambda kv: kv[1])[0]
        quotas[largest] -= 1
        allocated -= 1

    sampled: list[SatelliteRecord] = []
    for regime, items in sorted(groups.items()):
        items_copy = list(items)
        rng.shuffle(items_copy)
        sampled.extend(items_copy[: quotas[regime]])

    sampled.sort(key=lambda r: r.norad_id)
    return sampled
