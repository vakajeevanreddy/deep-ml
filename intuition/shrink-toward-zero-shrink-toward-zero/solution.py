def careful_slope(xs, ys, caution):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # caution >= 0: how much to distrust a slope built on little evidence
    # return the slope of the line y = slope * x
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    numerator = sum(x * y for x,y in zip(xs,ys))
    denominator = sum(x * x for x in xs) + caution
    return numerator/denominator