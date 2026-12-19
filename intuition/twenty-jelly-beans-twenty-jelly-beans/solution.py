def threshold(tests, overall):
    # tests: how many separate tests you run
    # overall: the chance of ANY false alarm you can live with, e.g. 0.05
    # return the threshold to use for each test
    if tests < 1:
        raise ValueError("tests must be at least 1")
    if not(0.0 <= overall <= 1.0):
        raise ValueError("over all must be [0,1]")
    return 1.0 - (1.0 - overall) ** (1.0 / tests)
