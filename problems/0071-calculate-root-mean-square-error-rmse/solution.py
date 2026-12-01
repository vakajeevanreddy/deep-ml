import numpy as np


def rmse(y_true, y_pred):
    try:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true and y_pred must be convertible to float arrays.") from exc

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true has shape {y_true.shape}, but y_pred has shape {y_pred.shape}."
        )

    if y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty.")

    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
        raise ValueError("y_true and y_pred must contain only finite numbers (no NaN or inf).")

    value = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return round(value, 3)