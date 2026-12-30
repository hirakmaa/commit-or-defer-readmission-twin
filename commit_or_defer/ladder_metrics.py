import numpy as np

SEED = 42


def logit_safe(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


def ece_quantile(yt, yp, n_bins=10):
    yt, yp = np.asarray(yt), np.asarray(yp)
    qs = np.unique(np.quantile(yp, np.linspace(0, 1, n_bins + 1)))
    if len(qs) < 2:
        return abs(float(yt.mean() - yp.mean()))
    return float(
        sum(
            (m.sum() / len(yp)) * abs(yt[m].mean() - yp[m].mean())
            for i in range(len(qs) - 1)
            if (m := (yp >= qs[i]) & (yp <= qs[i + 1] if i == len(qs) - 2 else yp < qs[i + 1])).any()
        )
    )


def boot_ci(yt, yp, fn, n_boot=1000):
    rb = np.random.RandomState(SEED)
    yt, yp = np.asarray(yt), np.asarray(yp)
    vals = []
    for _ in range(n_boot):
        idx = rb.choice(len(yt), len(yt), replace=True)
        if len(np.unique(yt[idx])) < 2:
            continue
        vals.append(fn(yt[idx], yp[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_boot_diff(yt, p1, p2, fn, n_boot=1000):
    rb = np.random.RandomState(SEED)
    yt, p1, p2 = np.asarray(yt), np.asarray(p1), np.asarray(p2)
    obs = float(fn(yt, p1) - fn(yt, p2))
    diffs = []
    for _ in range(n_boot):
        idx = rb.choice(len(yt), len(yt), replace=True)
        if len(np.unique(yt[idx])) < 2:
            continue
        diffs.append(fn(yt[idx], p1[idx]) - fn(yt[idx], p2[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pv = max(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1.0 / (n_boot + 1))
    return obs, float(lo), float(hi), float(pv)
