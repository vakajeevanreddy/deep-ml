import numpy as np


def model_fit_stats(X: np.ndarray, y: np.ndarray) -> tuple:
    """Residual standard error, R-squared and the overall F-statistic.

    Args:
        X (np.ndarray): (n, p) design matrix without an intercept column.
        y (np.ndarray): (n,) target.

    Returns:
        tuple: (rse, r2, f_stat) as floats. RSS == 0 gives (0.0, 1.0, inf).
    """
    # Your code here
    X_arr = np.asarray(X,dtype = float)
    y_arr = np.asarray(y,dtype = float).reshape(-1)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1,1)
    n,p = X_arr.shape
    df_resid = n - p - 1
    if df_resid <= 0:
        raise ValueError(
            f"Degrees of freedom n - p - 1 must be positive, got n={n}, p={p}."
        )
    D = np.column_stack([np.ones(n,dtype = float),X_arr])
    beta,_,_,_ = np.linalg.lstsq(D,y_arr,rcond = None)
    y_hat = D @ beta
    residuals = y_arr - y_hat
    rss = float(np.dot(residuals,residuals))

    y_centered = y_arr - np.mean(y_arr)
    tss = float(np.dot(y_centered ,y_centered))
    if np.isclose(rss, 0.0, atol=1e-12):
        return (0.0, 1.0, float("inf"))

    rse = float(np.sqrt(rss/df_resid))
    r2 = float(1.0 - rss / tss) if tss > 0.0 else 0.0
    explained = tss - rss
    f_stat = float((explained / p) / (rss / df_resid))
    return (rse,r2,f_stat)
