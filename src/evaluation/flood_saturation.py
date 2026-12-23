"""Analytical verifier for Eq. (5) escalation-flood saturation knees.

This module computes saturation knees analytically from calibrated service rates.
It is a verifier, not a full bundle evaluator.
"""
import numpy as np

LAM = 5000.0
E0 = 0.05

# Calibrated Tier 2 service capacities (flows per second) for the three locked
# operating regimes, derived from the audited manuscript service curves.
C_SOC = {
    "cicids_b256": 1113.330182,
    "cicids_q64": 855.733454,
    "unsw_q256": 758.496623,
}


def rho_star(c_soc, lam=LAM, e0=E0):
    return (c_soc / lam - e0) / (1.0 - e0)


def knee(c_soc, lam=LAM, e0=E0):
    """Saturation knee percentage from Eq. (5)."""
    r = rho_star(c_soc, lam, e0)
    return float(100.0 * r / (1.0 + r))


def cicids_b256():
    return knee(C_SOC["cicids_b256"])


def cicids_q64():
    return knee(C_SOC["cicids_q64"])


def unsw_q256():
    return knee(C_SOC["unsw_q256"])
