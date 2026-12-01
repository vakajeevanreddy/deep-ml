# --- cell 1 ---
import numpy as np


def split_and_baseline(X, y, train_frac, val_frac, test_frac, seed):
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    n_samples = len(y_arr)
    if n_samples != len(X_arr):
        raise ValueError("X and y must have same no.of rows")
    fracs = np.array([train_frac,val_frac,test_frac])
    if np.any(fracs < 0) or np.sum(fracs) <= 0:
        raise ValueError("Fold fractions must be non-negative sum must be positive")
    fracs = fracs / np.sum(fracs)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)

    n_train = int(np.floor(fracs[0] * n_samples))
    n_val = int(np.floor(fracs[1] * n_samples))

    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val :]

    if len(test_idx) == 0:
        return np.empty(0,dtype = float),train_idx,val_idx,test_idx
    if len(train_idx) == 0:
        fallback = float(np.mean(y_arr)) if n_samples > 0 else float(np.nan)
        return np.full(n_samples,fallback),train_idx,val_idx,test_idx
    X_train = X_arr[train_idx].reshape(len(train_idx),-1)
    y_train = y_arr[train_idx].reshape(len(train_idx))

    X_train_design = np.column_stack([np.ones(len(train_idx)),X_train])
    weights,_,_,_ = np.linalg.lstsq(X_train_design,y_train,rcond = None)

    X_test = X_arr[test_idx].reshape(len(test_idx), - 1)
    X_test_design = np.column_stack([np.ones(len(test_idx)),X_test])
    test_predictions = (X_test_design @ weights).reshape(len(test_idx))

    return test_predictions,train_idx,val_idx,test_idx