"""
Image-level bootstrap confidence intervals.

Resampling images with replacement is expressed as a multiplicity weight per image
(how many times it was drawn), so the matching done once in ``DetectionEval`` /
``ComplianceEval`` is reused for every resample.
"""
import numpy as np


def bootstrap(metric_fn, n_images, n_boot=1000, seed=0, alpha=0.05):
    """metric_fn(weights) -> float. Returns point estimate (all weights 1) and the
    percentile interval [alpha/2, 1 - alpha/2]."""
    rng = np.random.default_rng(seed)
    point = metric_fn(np.ones(n_images))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images)
        vals[b] = metric_fn(w)
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": float(point), "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot}


def paired_bootstrap_delta(metric_a, metric_b, n_images, n_boot=1000, seed=0, alpha=0.05):
    """CI for metric_b - metric_a on the same resampled images (paired), plus the
    share of resamples in which b is not better than a."""
    rng = np.random.default_rng(seed)
    point = metric_b(np.ones(n_images)) - metric_a(np.ones(n_images))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_images, n_images), minlength=n_images)
        vals[b] = metric_b(w) - metric_a(w)
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "p_not_better": float(np.mean(vals <= 0)), "n_boot": n_boot}


def mean_std(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": int(len(v))}
