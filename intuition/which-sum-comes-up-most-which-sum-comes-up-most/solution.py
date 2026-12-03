def chance_of_total(total, sides_a, sides_b):
    # total: the sum the two dice should add up to
    # sides_a, sides_b: how many faces each die has (6 for an ordinary die), numbered from 1
    # return the chance that one roll of the two dice adds up to total
    if total < 2 or total > sides_a + sides_b:
        return 0.0
    low = max(1,total - sides_b)
    high = min(sides_a, total - 1)
    favorable = max(0,high - low + 1)
    return favorable / (sides_a * sides_b)