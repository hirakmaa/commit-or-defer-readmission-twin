"""Commit-or-defer rule with conformal regret control."""

import numpy as np


def crc_low(score, loss, alpha):
    """largest lam s.t. (sum loss*1{score<=lam}+1)/(n+1)<=alpha  (loss in {0,1}; n = calibration rows of the conditioning class)"""
    n = len(score)
    k = int(np.floor(alpha * (n + 1) + 1e-9)) - 1  # allowed number of losses
    if k < 0:
        return -np.inf
    s = np.sort(score[loss.astype(bool)])
    return np.inf if len(s) <= k else np.nextafter(s[k], -np.inf)


def calibrate(c, stages, t3, alpha, beta):
    """c: dict of calibration arrays (y,p3,<score>). stages: list of (clear_score,alert_score,share)"""
    al3 = c['p3'] > t3
    pos = c['y'] == 1
    out = []
    for sc, sa, w in stages:
        lo = crc_low(c[sc][pos], al3[pos], alpha * w) if sc else -np.inf
        neg = ~al3
        hi = -crc_low(-c[sa][neg], np.ones(neg.sum()), beta * w) if sa else np.inf
        out.append((lo, hi))
    return out


def apply(c, stages, lam, t3):
    n = len(c['p3'])
    stage = np.full(n, 3)
    alert = c['p3'] > t3
    al3 = alert.copy()
    openm = np.ones(n, bool)
    for j, ((sc, sa, w), (lo, hi)) in enumerate(zip(stages, lam)):
        up = openm & (c[sa] >= hi) if sa else np.zeros(n, bool)
        cl = openm & ~up & (c[sc] <= lo) if sc else np.zeros(n, bool)
        alert = np.where(up, True, np.where(cl, False, alert))
        stage[up | cl] = j
        openm &= ~(up | cl)
    return stage, alert, al3


def report(c, stage, alert, al3, t3):
    y = c['y'] == 1
    n = len(y)
    e = stage < 3
    nb = lambda a: (a & y).sum() / n - (a & ~y).sum() / n * t3 / (1 - t3)
    return dict(
        early=e.mean(),
        early_clear=(e & ~alert).mean(),
        early_alert=(e & alert).mean(),
        recall=alert[y].mean(),
        recall3=al3[y].mean(),
        regret=(al3 & ~alert)[y].mean(),
        extra=(alert & ~al3)[~al3].mean(),
        alerts=alert.mean(),
        alerts3=al3.mean(),
        ppv=y[alert].mean(),
        ppv3=y[al3].mean(),
        nb=nb(alert),
        nb3=nb(al3),
        ppv_early=y[e & alert].mean() if (e & alert).any() else np.nan,
        ev_clear=y[e & ~alert].mean() if (e & ~alert).any() else np.nan,
    )
