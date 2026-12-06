import numpy as np

def bias_variance_decomp(predictions, y_true):
    """
    Compute the empirical bias-variance decomposition from bootstrap predictions.

    Args:
        predictions: array-like of shape (B, M) - predictions from B models at M test points
        y_true: array-like of shape (M,) - true target values

    Returns:
        dict with keys 'bias_squared', 'variance', 'mse'
    """
    preds = np.asarray(predictions,dtype = float)
    y = np.asarray(y_true,dtype = float)
    if preds.ndim != 2:
        raise ValueError("predictions must have shape (B, M)")
    if y.ndim != 1 or y.shape[0] != preds.shape[1]:
        raise ValueError("y_true must have shape (M,) matching predictions.shape[1].")
    mean_pred = np.mean(preds, axis = 0)
    bias_squared = float(np.mean((mean_pred - y_true)**2))
    variance = float(np.mean(np.mean((preds - mean_pred) ** 2, axis=0)))
    mse = float(np.mean(np.mean((preds - y) ** 2, axis=0)))
    return {
        "bias_squared" : bias_squared,
        "variance" : variance,
        "mse" : mse
    }
