import math
def chance_of_heads(flips, heads, p):
    # flips: how many times the coin is flipped
    # heads: how many heads you want, exactly
    # p: the chance that one flip lands heads, e.g. 0.5 for a fair coin
    # return the chance of exactly that many heads
    if not (0 <= heads <= flips):
        return 0.0
    if not (0.0 <= p <= 1.0):
        raise ValueError("Probability p must be between 0 and 1.")
    return math.comb(flips,heads) * (p ** heads) * ((1.0-p) ** (flips - heads))
