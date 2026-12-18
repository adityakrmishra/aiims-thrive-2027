"""Pure probability transforms. No file access, model calls, or target labels."""
import numpy as np


def checked(scores, source):
    p = np.asarray(scores, dtype=np.float64)
    if not 0 < source < 1 or p.ndim != 1 or not len(p) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Require a nonempty probability vector and interior training prior")
    return p


def bayes(scores, pi_train, pi_target):
    p = checked(scores, pi_train)
    if not 0 <= pi_target <= 1:
        raise ValueError("Target must be a probability")
    if pi_train == pi_target:
        return p.copy()
    pos = p * (pi_target / pi_train)
    neg = (1.0 - p) * ((1.0 - pi_target) / (1.0 - pi_train))
    if np.any((pos + neg) == 0):
        raise ValueError("Indeterminate posterior at a boundary")
    return pos / (pos + neg)


def estimate_em(scores, pi_train):
    """Saerens-style fixed-point label-shift estimation with no target supervision."""
    p = np.clip(checked(scores, pi_train), 1e-6, 1.0-1e-6)
    estimate = float(pi_train)
    trace = [estimate]
    for step in range(1, 201):
        nxt = float(bayes(p, pi_train, estimate).mean())
        trace.append(nxt)
        change = abs(nxt - estimate)
        estimate = nxt
        if change < 1e-7:
            break
    return bayes(p, pi_train, estimate), dict(pi_hat=estimate, iterations=step,
        converged=change < 1e-7, final_step=change, trace=trace,
        clipped=int(np.count_nonzero(p != scores)))
