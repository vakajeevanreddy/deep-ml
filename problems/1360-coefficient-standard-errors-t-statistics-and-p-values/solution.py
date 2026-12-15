import math

import numpy as np


def ols_inference(X: np.ndarray, y: np.ndarray) -> tuple:
    """Least-squares fit with an intercept, plus inference on each coefficient.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (coef, se, t, p), each a length-(p+1) array, intercept first.
    """
    # Your code here
    X_arr = np.asarray(X,dtype = float)
    if X_arr.ndim == 1:
        x_arr = X_arr.reshape(-1,1)
    y_arr = np.asarray(y,dtype = float).reshape(-1)
    n,p = X.shape
    df_residual = n - p - 1
    if df_residual <= 0:
        raise ValueError(f"Degrees of freedom n - p - 1 must be positive, got n={n}, p={p}.")
    D = np.column_stack([np.ones(n,dtype = float),X_arr])
    coef,_,_,_ = np.linalg.lstsq(D,y_arr,rcond = None)
    coef = np.asarray(coef,dtype = float).reshape(-1)

    residuals = y_arr - D @ coef
    rss = float(np.dot(residuals, residuals))
    sigma2 = rss/df_residual

    co_beta = sigma2 * np.linalg.inv(D.T @ D)
    se = np.sqrt(np.diag(co_beta))

    t_stats = coef / se
    sqrt2 = math.sqrt(2.0)
    p_val = np.array(
        [1.0 - math.erf(abs(float(tj))/sqrt2)for tj in t_stats],dtype = float
    )
    return (coef , se,t_stats,p_val)
