# --- cell 1 ---
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def _get_seed(random_state):
    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**31 - 1))
    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))
    return int(random_state)


def _sigma_floor(y):
    q25, q75 = np.percentile(y, [25, 75])
    scale = float(q75 - q25)
    if scale <= 0:
        scale = float(np.std(y))
    if scale <= 0:
        scale = 1.0
    return max(1e-6, 1e-3 * scale)


def _fit_mean_base(X_tr, y_tr, seed):
    n_tr, d = X_tr.shape
    if d <= 15 and n_tr >= 30:
        smooth = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            SplineTransformer(
                n_knots=min(5, max(2, n_tr // 2)),
                degree=2,
                include_bias=False,
            ),
            RidgeCV(alphas=np.logspace(-3, 4, 15)),
        )
    else:
        smooth = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 4, 15)),
        )
    smooth.fit(X_tr, y_tr)
    residuals = y_tr - smooth.predict(X_tr)
    gbdt = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=min(15, max(2, n_tr // 2)),
        l2_regularization=1.0,
        early_stopping=n_tr >= 200,
        n_iter_no_change=15,
        random_state=_get_seed(seed),
    )
    gbdt.fit(X_tr, residuals)
    return smooth, gbdt


def _pred_mean_base(base_model, X):
    smooth, gbdt = base_model
    return smooth.predict(X) + gbdt.predict(X)


def fit(X_train, y_train, random_state=42):
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("Invalid training feature dimensions")
    if len(y) != X.shape[0]:
        raise ValueError("X and y sample counts do not match")
    n = len(y)
    if n < 2:
        raise ValueError("At least 2 samples are required")
    if not np.isfinite(y).all():
        raise ValueError("Target contains NaN or infinity")
    if np.isinf(X).any():
        raise ValueError("Features contain infinity")

    seed = _get_seed(random_state)
    floor = _sigma_floor(y)

    if n < 5:
        base = _fit_mean_base(X, y, seed)
        residuals = y - _pred_mean_base(base, X)
        variance = max(float(np.mean(residuals ** 2)), floor ** 2)
        return {
            "mean_models": [base],
            "scale_models": [],
            "var_scale": 1.0,
            "floor": floor,
            "fallback_var": variance,
        }

    n_splits = min(5, max(2, n // 5))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(kf.split(X))

    oof_mu = np.zeros(n)
    mean_models = []
    for i, (tr, val) in enumerate(splits):
        base = _fit_mean_base(X[tr], y[tr], seed + i + 1)
        oof_mu[val] = _pred_mean_base(base, X[val])
        mean_models.append(base)

    # In fit(), replace the scale_models block with:
    sq_res = np.maximum((y - oof_mu) ** 2, floor ** 2)
    log_sq_res = np.log(sq_res)
    oof_log_var = np.zeros(n)
    scale_models = []
    for i, (tr, val) in enumerate(splits):
        s = HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.04,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=min(20, max(2, len(tr) // 20)),
            l2_regularization=5.0,
            early_stopping=len(tr) >= 200,
            n_iter_no_change=20,
            random_state=seed + 100 + i,
        )
        s.fit(X[tr], log_sq_res[tr])
        oof_log_var[val] = s.predict(X[val])
        scale_models.append(s)

    # Bias correction: E[log(eps^2)] = log(sigma^2) + psi(1/2) + log(2) ≈ log(sigma^2) - 1.2704
    oof_var = np.maximum(np.exp(oof_log_var + 1.2704), floor ** 2)
    var_scale = float(np.mean(sq_res) / np.mean(oof_var))
    if not np.isfinite(var_scale) or var_scale <= 0:
        var_scale = 1.0
    var_scale = float(np.clip(var_scale, 0.1, 10.0))
    return {
        "mean_models": mean_models,
        "scale_models": scale_models,
        "var_scale": var_scale,
        "floor": floor,
    }


def predict(model, X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if np.isinf(X).any():
        raise ValueError("Features contain infinity.")
    floor = model["floor"]
    mu = np.mean([_pred_mean_base(m, X) for m in model["mean_models"]], axis=0)
    if model["scale_models"]:
        log_var = np.mean([s.predict(X) for s in model["scale_models"]], axis=0)
        var = np.exp(np.clip(log_var + 1.2704, -50.0, 46.0)) * model["var_scale"]
    else:
        var = np.full(X.shape[0], model["fallback_var"])
    mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    var = np.nan_to_num(var, nan=floor ** 2, posinf=1e20, neginf=floor ** 2)
    sigma = np.maximum(np.sqrt(np.clip(var, 0.0, 1e20)), floor)
    return mu, sigma