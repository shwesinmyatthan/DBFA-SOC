"""Exact finite-sample Beta-Binomial overshoot verifier (Remark 1). Not a full bundle evaluator."""
from scipy.stats import betabinom


def overshoot_probability(n, k_val, alpha):
    n_test = n
    k_test = int(n_test * alpha)
    return float(betabinom.sf(k_test, n_test, k_val + 1, n - k_val))


def cicids2017():
    return overshoot_probability(311052, 684, 0.0025)


def unsw():
    return overshoot_probability(33727, 141, 0.005)
