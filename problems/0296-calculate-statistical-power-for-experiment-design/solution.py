import math
def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x/math.sqrt(2.0)))
def _norm_ppf(p):
    if p <= 0.0 or p >= 1.0:
        raise ValueError("probability p must be strictly between 0 and 1")
    if p < 0.5:
        return - _norm_ppf(1.0 - p)
    c0,c1,c2 = 2.515517,0.802853,0.010328
    d1,d2,d3 = 1.432788,0.189269,0.001308
    t = math.sqrt(-2.0 * math.log(1-p))
    num = c0 + c1 * t + c2 * t **2
    den = 1 + d1 * t + d2 * t ** 2 + d3 * t ** 3
    return t - num / den
def calculate_power(effect_size: float, sample_size_per_group: int, alpha: float = 0.05, two_tailed: bool = True) -> float:
    """
    Calculate statistical power for a two-sample z-test.
    
    Parameters:
    effect_size: Cohen's d (standardized effect size)
    sample_size_per_group: Number of observations per group
    alpha: Significance level (default 0.05)
    two_tailed: Whether the test is two-tailed (default True)
    
    Returns:
    Statistical power as a float rounded to 4 decimal places
    """
    # Your code here
    lam = effect_size * math.sqrt(sample_size_per_group / 2.0)
    if two_tailed:
        ZC = _norm_ppf(1.0 - alpha / 2.0)
        power = 1.0 - _norm_cdf(ZC - lam) + _norm_cdf(-ZC - lam)
    else:
        ZC = _norm_ppf(1.0 - alpha)
        power = 1.0 - _norm_cdf(ZC-lam)
    return round(power,4)