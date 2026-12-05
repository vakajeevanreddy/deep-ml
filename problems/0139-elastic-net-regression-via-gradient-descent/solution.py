import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    X = np.asarray(X,dtype = float)
    y = np.asarray(y,dtype = float)
    n_samples,n_features = X.shape

    weights = np.zeros(n_features , dtype = float)
    bias = 0.0
    
    for _ in range(max_iter):
        residual = X @ weights + bias - y
        grad_W = (X.T @ residual) / n_samples + alpha1 * np.sign(weights) + 2.0 * alpha2 * weights
        grad_b = float(np.mean(residual))
        weights -= learning_rate * grad_W
        bias -= learning_rate * grad_b
        if np.linalg.norm(grad_W, ord = 1) < tol:
            break
    return weights, float(bias)