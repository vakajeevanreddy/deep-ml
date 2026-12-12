import math


def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    n = len(xs)
    if n < 2:
        raise ValueError("at least two pairs are required for sample cov")

    if any(isinstance(x, bool) for x in xs) or any(isinstance(y, bool) for y in ys):
        raise TypeError("xs and ys must contain numeric values, not booleans")

    x_vals = [float(x) for x in xs]
    y_vals = [float(y) for y in ys]
    if any(not math.isfinite(v) for v in x_vals) or any(not math.isfinite(v) for v in y_vals):
        raise ValueError("xs and ys must contain only finite numbers")

    mean_xs = math.fsum(x_vals) / n
    mean_ys = math.fsum(y_vals) / n
    dx = [x - mean_xs for x in x_vals]
    dy = [y - mean_ys for y in y_vals]
    sum_xy = math.fsum(a * b for a,b in zip(dx,dy))
    sum_xx = math.fsum(a * a for a in dx)
    sum_yy = math.fsum(b * b for b in dy)

    denom = math.sqrt(sum_xx * sum_yy)
    if denom == 0.0:
        raise ValueError("correlation is undefined when all values in xs or ys are identical")
    return sum_xy / denom