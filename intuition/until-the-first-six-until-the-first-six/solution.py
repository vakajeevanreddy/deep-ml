def chance_first_on(roll, p):
    # roll: which roll it is, 1 for the first roll, 2 for the second, ...
    # p: the chance that one roll succeeds, e.g. 1/6 for a six on a die
    # return the chance that the first success comes on exactly this roll
    if roll < p:
        return 0.0
    if not (0.0 <= p <= 1.0):
        raise ValueError("Probability p must be between 0 and 1")
    return ((1.0 - p) ** (roll - 1)) * p
