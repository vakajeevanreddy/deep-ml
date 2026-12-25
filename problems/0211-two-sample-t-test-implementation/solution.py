import math
import numpy as np


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function."""
    max_iter, eps = 200, 3e-12
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1.0 - x) * b - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def two_sample_t_test(
    sample1: list[float], sample2: list[float], alpha: float = 0.05
) -> dict:
    """Perform a two-sample independent t-test (Welch's t-test)."""
    x1 = np.asarray(sample1, dtype=float)
    x2 = np.asarray(sample2, dtype=float)
    n1, n2 = len(x1), len(x2)
    if n1 < 2 or n2 < 2:
        raise ValueError("Each sample must contain at least 2 observations.")

    mean1, mean2 = np.mean(x1), np.mean(x2)
    var1, var2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
    se1 = var1 / n1
    se2 = var2 / n2
    se_diff = np.sqrt(se1 + se2)
    if se_diff == 0:
        raise ValueError("Both samples have zero variance; t-statistic is undefined.")

    t_stat = (mean1 - mean2) / se_diff
    df_num = (se1 + se2) ** 2
    df_den = (se1 ** 2) / (n1 - 1) + (se2 ** 2) / (n2 - 1)
    df = df_num / df_den

    beta_x = df / (df + t_stat ** 2)
    p_val = _betainc(0.5 * df, 0.5, beta_x)

    reject_null = bool(p_val < alpha)
    decision = (
        "Reject the null hypothesis"
        if reject_null
        else "Fail to reject the null hypothesis"
    )
    s_avg = np.sqrt((var1 + var2) / 2.0)
    cohens_d = (mean1 - mean2) / s_avg

    return {
        "t_statistic": float(t_stat),
        "degrees_of_freedom": float(df),
        "p_value": float(p_val),
        "alpha": float(alpha),
        "reject_null": reject_null,
        "decision": decision,
        "cohens_d": float(cohens_d),
    }