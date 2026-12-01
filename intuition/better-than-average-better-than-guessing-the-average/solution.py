import numpy as np
def fit_score(actual, predicted):
    # actual, predicted: one number per day
    # return 1 for perfect, 0 for no better than always guessing the average
    actual = np.asarray(actual, dtype = np.float64)
    predicted = np.asarray(predicted,dtype = np.float64)
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return 1.0 - ss_res / ss_tot