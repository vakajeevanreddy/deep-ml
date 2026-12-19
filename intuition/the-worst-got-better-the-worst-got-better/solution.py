import numpy as np


def expected_retest(first, second, score):
    first_array = np.asarray(first, dtype=float)
    second_array = np.asarray(second, dtype=float)
    mean1, mean2 = np.mean(first_array), np.mean(second_array)
    sd1, sd2 = np.std(first_array), np.std(second_array)
    if sd1 == 0 or sd2 == 0:
        return float(mean2)
    r = np.corrcoef(first_array, second_array)[0, 1]
    return float(mean2 + r * (sd2 / sd1) * (score - mean1))