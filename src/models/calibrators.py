"""Validation-locked Mode A and Mode B calibrators."""
import numpy as np


def probabilities(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def apply_calibrator(logits, fit):
    bias = np.asarray(fit["bias"], dtype=np.float64)
    if fit["kind"] == "a":
        return probabilities((logits + bias) / float(fit["temperature"]))
    return probabilities(logits / float(fit["temperature"]) + bias)
