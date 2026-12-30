"""config 模块单元测试。"""

import pytest

from conjunction.config import CovarianceModelConfig, ScreeningConfig


def test_default_config_values():
    cfg = ScreeningConfig()
    cfg.validate()
    assert cfg.duration_hours == 24.0
    assert cfg.miss_distance_km == 10.0
    assert cfg.combined_radius_m == 20.0
    assert cfg.max_tle_age_hours == 120.0
    assert cfg.max_eccentricity == 0.99
    assert cfg.min_perigee_alt_km == 120.0
    assert cfg.enable_hoots is True
    assert cfg.enable_smart_sieve is True
    assert isinstance(cfg.covariance, CovarianceModelConfig)


def test_invalid_config_raises():
    with pytest.raises(ValueError, match="duration_hours"):
        ScreeningConfig(duration_hours=0.0).validate()
    with pytest.raises(ValueError, match="max_tle_age_hours"):
        ScreeningConfig(max_tle_age_hours=-1.0).validate()
    with pytest.raises(ValueError, match="max_eccentricity"):
        ScreeningConfig(max_eccentricity=1.0).validate()
