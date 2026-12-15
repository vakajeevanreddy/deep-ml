import math


def surprise(heads: int, flips: int) -> float:
    if flips < 0 or heads < 0 or heads > flips:
        return 0.0
    expected = flips / 2
    dist = abs(heads - expected)
    extreme_count = sum(
        math.comb(flips, k)
        for k in range(flips + 1)
        if abs(k - expected) >= dist - 1e-12
    )
    return extreme_count / (2**flips)