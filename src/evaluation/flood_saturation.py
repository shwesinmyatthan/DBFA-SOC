"""Analytical escalation-flood saturation knees (Eq. 5)."""

def knee(load_ratio):
    return 100.0 * load_ratio / (1.0 + load_ratio)


def cicids_b256():
    return knee(15.38 / 84.62)


def cicids_q64():
    return knee(11.31 / 88.69)


def unsw_q256():
    return knee(9.67 / 90.33)
