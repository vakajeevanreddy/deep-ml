import numpy as np


def bonferroni(pvals, alpha):
    # TODO: adjusted = min(1, m p); reject p <= alpha / m
    p = np.asarray(pvals,dtype = float)
    m = p.size
    if m == 0:
        return np.array([],dtype = float), np.array([],dtype = bool)
    adjusted = np.minimum(1,m*p)
    reject = p <= alpha / m
    return np.round(adjusted,4),reject

def holm(pvals, alpha):
    # TODO: sorted running max of (m - j + 1) p_(j), capped at 1, mapped back; reject adjusted <= alpha
    p = np.asarray(pvals)
    m = p.size
    if  m == 0:
        return np.array([],dtype = float),np.array([],dtype = bool)
    order = np.argsort(pvals,kind = "stable")
    inv_order = np.argsort(order)
    p_sorted = p[order]
    weights = np.arange(m,0,-1,dtype = float)
    raw_adj_sorted = np.minimum(1.0,weights * p_sorted)
    adjust_sorted = np.maximum.accumulate(raw_adj_sorted)

    adjusted = adjust_sorted[inv_order]
    reject = adjusted <= alpha
    return np.round(adjusted,4),reject


def benjamini_hochberg(pvals, q):
    # TODO: sorted running min from the top of m p_(j) / j, capped at 1, mapped back; reject adjusted <= q
    p = np.array(pvals)
    m = p.size
    if m == 0:
         return np.array([],dtype = float),np.array([],dtype = bool)
    order = np.argsort(p,kind = "stable")
    inv_order = np.argsort(order)

    p_sorted = p[order]
    ranks = np.arange(1,m+1,dtype = float)
    raw_q_sorted =np.minimum(1.0,(m/ranks)*p_sorted)

    q_sorted = np.minimum.accumulate(raw_q_sorted[::-1])[::-1]
    adjusted = q_sorted[inv_order]
    reject = adjusted <= q
    return np.round(adjusted,4),reject