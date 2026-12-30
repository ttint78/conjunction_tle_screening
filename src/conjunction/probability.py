"""经验 RTN 协方差模型、B 平面投影与 2D 碰撞概率解析/数值计算。

本模块承担两个职责：
1. 将两颗卫星各自 RTN 坐标系下的经验位置误差协方差旋转到 EME2000 惯性系并相加，
   再投影到以相对速度 v_rel 为法向的 2D 遭遇平面（B-plane），并化为协方差主轴坐标；
2. 提供纯 Python/NumPy 实现的 Foster/Alfano 2D 高斯极坐标积分与 Alfriend 1999 最大碰撞概率
   解析公式，用于与 Orekit 内置 ``Alfano2005`` / ``Alfriend1999Max`` 交叉验证及教学推导对照。

重要免责声明：
TLE 本身不含真实误差协方差矩阵，本模块的 RTN 经验标准差仅用于演示概率计算流程，
不可直接作为真实航天器机动规避决策依据。
"""

from __future__ import annotations

import math

import numpy as np

from .config import CovarianceModelConfig


def empirical_rtn_sigma_m(age_hours: float, cov_cfg: CovarianceModelConfig) -> tuple[float, float, float]:
    """根据 (TCA - TLE_epoch) 的小时数计算 RTN 三轴经验位置标准差 [m]。"""
    dt_h = abs(age_hours)
    sr = min(cov_cfg.max_sigma_m, cov_cfg.sigma_r_base_m + cov_cfg.sigma_r_rate_m_per_h * dt_h)
    st = min(cov_cfg.max_sigma_m, cov_cfg.sigma_t_base_m + cov_cfg.sigma_t_rate_m_per_h * dt_h)
    sn = min(cov_cfg.max_sigma_m, cov_cfg.sigma_n_base_m + cov_cfg.sigma_n_rate_m_per_h * dt_h)
    return sr, st, sn


def empirical_rtn_covariance_m2(age_hours: float, cov_cfg: CovarianceModelConfig) -> np.ndarray:
    """返回 RTN 坐标系下的 3×3 对角经验位置协方差矩阵 [m^2]。"""
    sr, st, sn = empirical_rtn_sigma_m(age_hours, cov_cfg)
    return np.diag([sr * sr, st * st, sn * sn]).astype(np.float64)


def rtn_to_eci_matrix(r_vec: np.ndarray, v_vec: np.ndarray) -> np.ndarray:
    """构造从 RTN（径向-沿迹-法向）到惯性系（如 EME2000）的正交旋转矩阵 M。

    列向量定义：
        R_hat = r / ||r||                 （径向，指向卫星）
        N_hat = (r × v) / ||r × v||       （轨道面法向，与角动量同向）
        T_hat = N_hat × R_hat             （横向/沿迹，对近圆轨即速度方向）
    对于任意 RTN 向量 x_rtn，其惯性系表示为 x_eci = M @ x_rtn，
    协方差旋转为 P_eci = M @ P_rtn @ M.T。
    """
    r = np.asarray(r_vec, dtype=np.float64)
    v = np.asarray(v_vec, dtype=np.float64)
    r_hat = r / np.linalg.norm(r)
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h)
    if h_norm < 1e-12:
        raise ValueError("位置与速度共线，无法构建 RTN 坐标系")
    n_hat = h / h_norm
    t_hat = np.cross(n_hat, r_hat)
    return np.column_stack([r_hat, t_hat, n_hat])


def b_plane_basis(r_rel: np.ndarray, v_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构建短期交会遭遇平面（B-plane / Encounter Frame）的正交基 (e1, e2, z_hat)。

    定义：
    - 法向 z_hat = v_rel / ||v_rel||（相对运动方向，短期交会中认为两星在平面两侧直线穿越）；
    - 在垂直于 z_hat 的平面内，将相对位置 r_rel 投影作为第一轴 e1（若 r_rel≈0 则任取正交轴）；
    - 第二轴 e2 = z_hat × e1。
    """
    v = np.asarray(v_rel, dtype=np.float64)
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-9:
        raise ValueError("相对速度过小，无法构建短期交会 B 平面")
    z_hat = v / v_norm

    r = np.asarray(r_rel, dtype=np.float64)
    r_perp = r - np.dot(r, z_hat) * z_hat
    r_perp_norm = float(np.linalg.norm(r_perp))
    if r_perp_norm > 1e-9:
        e1 = r_perp / r_perp_norm
    else:
        # 精确迎面命中（r_rel 几乎为 0）：选取与 z_hat 夹角足够大的坐标轴构造正交基
        trial = np.array([1.0, 0.0, 0.0]) if abs(z_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(z_hat, trial)
        e1 /= np.linalg.norm(e1)
    e2 = np.cross(z_hat, e1)
    return e1, e2, z_hat


def project_to_b_plane(
    r_rel_m: np.ndarray,
    v_rel_m_s: np.ndarray,
    cov_rel_m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将三维相对位置与联合协方差矩阵投影到 2D B 平面。"""
    e1, e2, _z = b_plane_basis(r_rel_m, v_rel_m_s)
    proj = np.vstack([e1, e2])  # [2, 3]
    b_2d = proj @ np.asarray(r_rel_m, dtype=np.float64)
    cov_b = proj @ np.asarray(cov_rel_m2, dtype=np.float64) @ proj.T
    # 保证数值严格对称
    cov_b = 0.5 * (cov_b + cov_b.T)
    return b_2d, cov_b


def to_principal_b_plane(b_2d_m: np.ndarray, cov_b_m2: np.ndarray) -> tuple[float, float, float, float]:
    """将 2D B 平面协方差矩阵对角化到主轴坐标系，返回 (xm, ym, sigma_x, sigma_y)。"""
    eigvals, eigvecs = np.linalg.eigh(cov_b_m2)
    # 特征值保护，防止浮点误差导致微小负值
    eigvals = np.maximum(eigvals, 1e-12)
    b_rot = eigvecs.T @ b_2d_m
    return (
        float(b_rot[0]),
        float(b_rot[1]),
        float(math.sqrt(eigvals[0])),
        float(math.sqrt(eigvals[1])),
    )


def foster_2d_pc_numeric(
    xm: float,
    ym: float,
    sigma_x: float,
    sigma_y: float,
    radius_m: float,
    n_r: int = 32,
    n_theta: int = 64,
) -> float:
    """用极坐标 Gauss-Legendre 数值积分计算 Foster/Alfano 2D 碰撞概率。

    公式：
        Pc = (1 / (2π σ_x σ_y)) ∬_{x²+y² <= R²}
             exp( -0.5 * ( ((x - x_m)/σ_x)² + ((y - y_m)/σ_y)² ) ) dx dy
    作极坐标变换 x = r cos θ, y = r sin θ, dx dy = r dr dθ 后在 [0, R] × [0, 2π] 积分。
    """
    if radius_m <= 0.0:
        return 0.0
    if sigma_x <= 0.0 or sigma_y <= 0.0:
        raise ValueError("sigma_x 和 sigma_y 必须为正数")

    # 径向 [0, R] 上的 Gauss-Legendre 节点与权重
    xi_r, wi_r = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * radius_m * (xi_r + 1.0)
    w_r = 0.5 * radius_m * wi_r

    # 角度 [0, 2π] 均匀梯形积分（周期光滑函数呈指数收敛）
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    d_theta = 2.0 * math.pi / n_theta

    x = r[:, None] * np.cos(theta)[None, :]
    y = r[:, None] * np.sin(theta)[None, :]
    exponent = -0.5 * (((x - xm) / sigma_x) ** 2 + ((y - ym) / sigma_y) ** 2)
    integrand = np.exp(exponent) * r[:, None]

    integral = float(np.sum(w_r[:, None] * integrand) * d_theta)
    pc = integral / (2.0 * math.pi * sigma_x * sigma_y)
    return float(max(0.0, min(1.0, pc)))


def alfriend_1999_max_pc_analytic(
    xm: float,
    ym: float,
    sigma_x: float,
    sigma_y: float,
    radius_m: float,
) -> float:
    """Alfriend (1999) 最大碰撞概率上界（小硬球半径近似闭式解）。

    在保持协方差形状（长短轴比例与方向）不变的前提下，对协方差整体乘以任意缩放因子 k²，
    关于 k 求 2D 高斯密度在硬球圆盘面积 πR² 上的最大值：
        d_M² = (x_m / σ_x)² + (y_m / σ_y)²
        Pc_max = R² / (e · σ_x · σ_y · d_M²)   （钳制到 [0, 1]）
    对于缺少真实协方差的 TLE 数据，Pc_max 具有极好的保守预警参考意义。
    """
    if radius_m <= 0.0:
        return 0.0
    if sigma_x <= 0.0 or sigma_y <= 0.0:
        raise ValueError("sigma_x 和 sigma_y 必须为正数")

    d_m2 = (xm / sigma_x) ** 2 + (ym / sigma_y) ** 2
    if d_m2 <= 1e-18:
        return 1.0
    pc_max = (radius_m * radius_m) / (math.e * sigma_x * sigma_y * d_m2)
    return float(max(0.0, min(1.0, pc_max)))


def is_in_dilution_region(mahalanobis_dist: float) -> bool:
    """判断短期交会是否处于 NASA 手册定义的概率稀释区（Probability Dilution Region）。

    依据 NASA-SP-20205011318 Rev 2（Vol 2 Appendix M.4）：
    当马氏距离 d_M < sqrt(2) ≈ 1.4142 时，随着协方差按比例缩小（定轨更准），
    2D 碰撞概率 Pc 反而会升高直至达到 Pc_max（发生在 d_M' = sqrt(2) 处）。
    因此该区域内的“低 Pc”不能直接解读为“安全”，需要结合 Pc_max 与后续定轨关注。
    """
    return mahalanobis_dist < math.sqrt(2.0)


def classify_nasa_risk_level(
    miss_distance_m: float,
    hbr_m: float,
    pc: float | None,
    pc_max: float | None,
    in_dilution: bool | None,
    encounter_type: str,
) -> str:
    """按 NASA-SP-20205011318 Rev 2（Vol 1 p.44-46 & Vol 2 Appendix M.5）对事件分级。

    - ``NON_SHORT_TERM``：低相对速度/长时伴飞，短期 2D Pc 不适用；
    - ``HIGH``：Pc >= 1e-4（工业界常用规避参考阈值）或 d_min < HBR；
    - ``DILUTION_WATCH``：Pc < 1e-4 但处于概率稀释区且 Pc_max >= 1e-4
      （提示“协方差过大可能掩盖真实风险”，建议补充高精度定轨数据）；
    - ``MEDIUM``：1e-7 <= Pc < 1e-4（黄色关注级）；
    - ``LOW``：Pc < 1e-7 且不在高风险稀释区。
    """
    if encounter_type != "SHORT_TERM" or pc is None:
        return "NON_SHORT_TERM"
    if miss_distance_m < hbr_m or pc >= 1e-4:
        return "HIGH"
    if in_dilution and pc_max is not None and pc_max >= 1e-4:
        return "DILUTION_WATCH"
    if pc >= 1e-7:
        return "MEDIUM"
    return "LOW"

