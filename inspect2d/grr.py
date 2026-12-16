"""Gauge R&R by two-way ANOVA: how much of the variation is the measurement, not the parts."""
import numpy as np


def gauge_rr(x, tolerance):
    """x has shape (parts, operators, repeats). tolerance is the full width of the spec, upper minus lower.

    Returns standard deviations and the gauge share of the tolerance, 6 * sigma / tolerance.
    """
    x = np.asarray(x, float)
    p, o, r = x.shape
    if min(p, o, r) < 2:
        raise ValueError("need at least 2 parts, 2 operators and 2 repeats")
    grand, part, oper, cell = x.mean(), x.mean((1, 2)), x.mean((0, 2)), x.mean(2)
    ms_part = o * r * ((part - grand) ** 2).sum() / (p - 1)
    ms_oper = p * r * ((oper - grand) ** 2).sum() / (o - 1)
    ms_inter = r * ((cell - part[:, None] - oper[None] + grand) ** 2).sum() / ((p - 1) * (o - 1))
    ms_error = ((x - cell[..., None]) ** 2).sum() / (p * o * (r - 1))
    repeatability = ms_error
    interaction = max((ms_inter - ms_error) / r, 0)
    reproducibility = max((ms_oper - ms_inter) / (p * r), 0) + interaction
    gauge = repeatability + reproducibility
    part_var = max((ms_part - ms_inter) / (o * r), 0)
    return {"repeatability": float(np.sqrt(repeatability)), "reproducibility": float(np.sqrt(reproducibility)),
            "gauge": float(np.sqrt(gauge)), "part": float(np.sqrt(part_var)),
            "percent_tolerance": float(600 * np.sqrt(gauge) / tolerance)}


def wilson(k, n, z=1.96):
    """95% interval for a rate. Unlike the textbook formula it stays honest at 0 of n."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z / d * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(mid - half, 0.0), min(mid + half, 1.0)
