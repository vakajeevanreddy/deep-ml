import math


def most_likely_coin(flips, coins):
    if not coins:
        raise ValueError("`coins` must not be empty.")

    heads = 0
    total = 0
    for flip in flips:
        total += 1
        if isinstance(flip, str):
            if flip.upper() == "H":
                heads += 1
            elif flip.upper() != "T":
                raise ValueError(f"Unexpected flip value: {flip!r}")
        elif flip is True or flip == 1:
            heads += 1
        elif flip is not False and flip != 0:
            raise ValueError(f"Unexpected flip value: {flip!r}")

    tails = total - heads
    best_idx = 0
    best_log_likelihood = float("-inf")

    for idx, p in enumerate(coins):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Coin probability out of range [0, 1]: {p}")

        if p == 0.0:
            log_lik = 0.0 if heads == 0 else float("-inf")
        elif p == 1.0:
            log_lik = 0.0 if tails == 0 else float("-inf")
        else:
            log_lik = heads * math.log(p) + tails * math.log(1.0 - p)

        # Indented inside the loop so every coin is compared
        if log_lik > best_log_likelihood:
            best_log_likelihood = log_lik
            best_idx = idx

    return best_idx