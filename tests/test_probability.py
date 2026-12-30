"""碰撞概率模块（B 平面投影、Foster/Alfano 2D Pc 与 Alfriend 1999 Pc_max）交叉验证测试。"""

import math

import numpy as np

from conjunction.config import CovarianceModelConfig
from conjunction.orekit_engine import init_orekit
from conjunction.probability import (
    alfriend_1999_max_pc_analytic,
    empirical_rtn_covariance_m2,
    foster_2d_pc_numeric,
    project_to_b_plane,
    rtn_to_eci_matrix,
    to_principal_b_plane,
)


def test_rtn_rotation_and_b_plane_orthogonality():
    r = np.array([7000.0e3, 0.0, 0.0])
    v = np.array([0.0, 7.5e3, 0.0])
    m = rtn_to_eci_matrix(r, v)
    assert np.allclose(m.T @ m, np.eye(3), atol=1e-12)
    assert np.allclose(m, np.eye(3), atol=1e-12)

    cov_rtn = empirical_rtn_covariance_m2(24.0, CovarianceModelConfig())
    r_rel = np.array([300.0, 10.0, 400.0])
    v_rel = np.array([0.0, 12000.0, 0.0])
    b_2d, cov_b = project_to_b_plane(r_rel, v_rel, cov_rtn)
    # 沿 v_rel 的 y 分量被投影消去，B 平面 miss 距离为 sqrt(300^2 + 400^2) = 500 m
    assert math.isclose(float(np.linalg.norm(b_2d)), 500.0, rel_tol=1e-9)
    assert np.allclose(cov_b, cov_b.T, atol=1e-12)

    xm, ym, sx, sy = to_principal_b_plane(b_2d, cov_b)
    assert math.isclose(math.hypot(xm, ym), 500.0, rel_tol=1e-9)
    assert sx > 0 and sy > 0


def test_numeric_pc_matches_orekit_alfano_2005_and_alfriend_1999_max():
    init_orekit()
    from org.orekit.ssa.collision.shorttermencounter.probability.twod import (
        Alfano2005,
        Alfriend1999Max,
    )

    alfano = Alfano2005()
    alfriend_max = Alfriend1999Max()

    cases = [
        (100.0, 50.0, 120.0, 450.0, 20.0),
        (500.0, 800.0, 150.0, 900.0, 30.0),
    ]
    for xm, ym, sx, sy, rad in cases:
        pc_orekit = alfano.compute(xm, ym, sx, sy, rad).getValue()
        pc_num = foster_2d_pc_numeric(xm, ym, sx, sy, rad)
        assert math.isclose(pc_num, pc_orekit, rel_tol=1e-4, abs_tol=1e-10)

        pc_max_orekit = min(1.0, max(0.0, alfriend_max.compute(xm, ym, sx, sy, rad).getValue()))
        pc_max_ana = alfriend_1999_max_pc_analytic(xm, ym, sx, sy, rad)
        assert 0.0 <= pc_orekit <= pc_max_orekit <= 1.0
        assert math.isclose(pc_max_ana, pc_max_orekit, rel_tol=1e-6, abs_tol=1e-10)

    # 零 miss 距离时，Orekit Alfano2005 正常计算，解析 Alfriend Pc_max 安全钳制为 1.0
    pc0 = alfano.compute(0.0, 0.0, 100.0, 200.0, 20.0).getValue()
    assert math.isclose(foster_2d_pc_numeric(0.0, 0.0, 100.0, 200.0, 20.0), pc0, rel_tol=1e-4)
    assert alfriend_1999_max_pc_analytic(0.0, 0.0, 100.0, 200.0, 20.0) == 1.0


def test_nasa_dilution_region_and_risk_levels():
    from conjunction.probability import classify_nasa_risk_level, is_in_dilution_region

    assert is_in_dilution_region(1.0) is True
    assert is_in_dilution_region(1.42) is False
    assert classify_nasa_risk_level(500.0, 20.0, 2e-4, 5e-4, False, "SHORT_TERM") == "HIGH"
    assert classify_nasa_risk_level(15.0, 20.0, 1e-8, 1e-6, False, "SHORT_TERM") == "HIGH"
    assert classify_nasa_risk_level(500.0, 20.0, 1e-6, 5e-4, True, "SHORT_TERM") == "DILUTION_WATCH"
    assert classify_nasa_risk_level(500.0, 20.0, 5e-6, 5e-5, False, "SHORT_TERM") == "MEDIUM"
    assert classify_nasa_risk_level(500.0, 20.0, 1e-9, 1e-8, False, "SHORT_TERM") == "LOW"
    assert classify_nasa_risk_level(500.0, 20.0, None, None, None, "NON_SHORT_TERM") == "NON_SHORT_TERM"

