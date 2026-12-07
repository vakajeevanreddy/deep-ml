import numpy as np
from sklearn.linear_model import LassoCV, Ridge


def recover(X, y, groups):
    N, D = X.shape
    col_norms = np.linalg.norm(X, axis=0)
    col_norms = np.where(col_norms == 0, 1.0, col_norms)
    X_norm = X / col_norms

    U, S, Vt = np.linalg.svd(X_norm, full_matrices=False)
    ratios = S[:-1] / np.maximum(S[1:], 1e-12)
    spikes = np.where(ratios[:15] > 2.5)[0]
    if len(spikes) > 0:
        r = spikes[-1] + 1
        floor = S[r]
        scale = floor / S[:r]
        P_y = y - U[:, :r] @ ((1.0 - scale)[:, None] * (U[:, :r].T @ y[:, None])).ravel()
        P_x = X_norm - U[:, :r] @ ((1.0 - scale)[:, None] * (U[:, :r].T @ X_norm))
    else:
        P_x, P_y = X_norm, y

    lasso_cv = LassoCV(cv=5, fit_intercept=False, n_jobs=-1, max_iter=5000, tol=1e-5)
    lasso_cv.fit(P_x, P_y)

    w = lasso_cv.coef_.copy()
    alpha_base = lasso_cv.alpha_
    resid = P_y - P_x @ w
    df = min(np.sum(np.abs(w) > 1e-8), int(0.7 * N))
    sigma_hat = np.linalg.norm(resid) / np.sqrt(max(N - df, 1))
    snr_est = np.linalg.norm(P_y) / max(np.linalg.norm(resid), 1e-12)

    abs_w = np.abs(w)
    is_grouped = False
    if np.sum(abs_w > 0) > 5 and len(abs_w) > 1:
        autocorr = np.corrcoef(abs_w[:-1], abs_w[1:])[0, 1]
        is_grouped = np.nan_to_num(autocorr) > 0.25

    for it in range(4):
        if is_grouped:
            kernel = np.ones(7)
            energy = np.sqrt(np.convolve(w ** 2, kernel, mode="same"))
        else:
            energy = np.abs(w)

        eps = max(sigma_hat / np.sqrt(N), 0.1 * np.quantile(energy, 0.95) * (0.5 ** it))
        weights = 1.0 / (energy + eps)
        weights /= np.mean(weights)
        X_weighted = P_x / weights[None, :]
        inner_cv = LassoCV(
            alphas=np.geomspace(alpha_base * 2.0, alpha_base * 0.05, 15),
            cv=5,
            fit_intercept=False,
            n_jobs=-1,
            max_iter=5000,
            tol=1e-5,
        )
        inner_cv.fit(X_weighted, P_y)
        w = inner_cv.coef_ / weights

    sorted_w = np.sort(np.abs(w))[::-1]
    nz = sorted_w[sorted_w > 1e-8]
    has_sharp_gap = (
        (len(nz) < 0.45 * N)
        and (len(nz) > 0)
        and (nz[-1] > 2.0 * sigma_hat / np.sqrt(N))
    )
    if has_sharp_gap and snr_est > 5.0:
        supp = np.where(np.abs(w) > 0.5 * sigma_hat / np.sqrt(N))[0]
        if 0 < len(supp) < 0.75 * N:
            ridge_alpha = (sigma_hat ** 2) / max(np.mean(w[supp] ** 2), 1e-8)
            ridge = Ridge(alpha=ridge_alpha, fit_intercept=False)
            ridge.fit(X_norm[:, supp], y)
            w_final = np.zeros(D)
            w_final[supp] = ridge.coef_
            w = w_final

    return w / col_norms