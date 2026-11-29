from collections import defaultdict


def target_encode(train_cats: list, y: list, m: float, folds=None, test_cats=None) -> dict:
    """Smoothed target encoding with optional out-of-fold training values."""
    n = len(train_cats)
    if len(y) != n:
        raise ValueError("train_cats and y must have same length")
    if m < 0:
        raise ValueError("Smoothing strength m must be >= 0.")

    def _encode_from_refs(ref_indices, target_cats):
        if not ref_indices:
            mu = 0.0
            return [round(mu, 4) for _ in target_cats]

        total_sums = 0.0
        cat_sum = defaultdict(float)
        cat_counts = defaultdict(int)

        for index in ref_indices:
            c = train_cats[index]
            val = float(y[index])
            total_sums += val
            cat_sum[c] += val
            cat_counts[c] += 1

        mu = total_sums / len(ref_indices)
        denom_base = float(m)

        encoded = []
        for c in target_cats:
            nc = cat_counts.get(c, 0)
            if nc == 0:
                score = mu
            else:
                sc = cat_sum[c]
                score = (sc + m * mu) / (nc + denom_base)
            encoded.append(round(float(score), 4))
        return encoded

    if n == 0:
        train_encoded = []
        if folds is not None and len(set(folds)) < 2:
            raise ValueError("folds must contain at least 2 distinct fold ids")
    elif folds is None:
        all_indices = list(range(n))
        train_encoded = _encode_from_refs(all_indices, train_cats)
    else:
        if len(folds) != n:
            raise ValueError("folds must have same length as train_cats")
        if len(set(folds)) < 2:
            raise ValueError("folds must contain at least 2 distinct fold ids.")

        fold_to_indices = defaultdict(list)
        for index, f_id in enumerate(folds):
            fold_to_indices[f_id].append(index)

        fold_cache = {}
        for f_id in fold_to_indices:
            ref_index = [
                idx for other_f, idxs in fold_to_indices.items() if other_f != f_id for idx in idxs
            ]
            fold_cache[f_id] = _encode_from_refs(ref_index, train_cats)

        train_encoded = [fold_cache[folds[i]][i] for i in range(n)]

    if test_cats is None:
        test_encoded = []
    else:
        test_encoded = _encode_from_refs(list(range(n)), test_cats)

    return {"train": train_encoded, "test": test_encoded}