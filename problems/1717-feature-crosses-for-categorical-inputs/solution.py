import numpy as np


def cross_features(X, levels, pairs):
    # X: list of rows of categorical values; levels[f]: ordered values of feature f
    # pairs: list of (i, j) feature indices to cross
    # return (Phi, names)
    N = len(X)
    F = len(levels)
    level_maps = [{val: index for index, val in enumerate(lvls)} for lvls in levels]

    names = ["1"]
    for f, lvls in enumerate(levels):
        for v in lvls:
            names.append(f"{f}={v}")
    for i, j in pairs:
        for v in levels[j]:
            for u in levels[i]:
                names.append(f"{i}={u}&{j}={v}")

    K = len(names)
    Phi = np.zeros((N, K), dtype=float)
    if N == 0:
        return Phi, names

    Phi[:, 0] = 1.0

    main_offsets = []
    col_cursor = 1
    for lvls in levels:
        main_offsets.append(col_cursor)
        col_cursor += len(lvls)

    pair_offsets = []
    for i, j in pairs:
        pair_offsets.append(col_cursor)
        col_cursor += len(levels[i]) * len(levels[j])

    for n, row in enumerate(X):
        row_indices = [level_maps[f].get(row[f], -1) for f in range(F)]

        for f in range(F):
            index = row_indices[f]
            if index != -1:
                Phi[n, main_offsets[f] + index] = 1.0

        for p_idx, (i, j) in enumerate(pairs):
            index_i = row_indices[i]
            index_j = row_indices[j]
            if index_i != -1 and index_j != -1:
                offset = pair_offsets[p_idx] + index_j * len(levels[i]) + index_i
                Phi[n, offset] = 1.0

    return Phi, names