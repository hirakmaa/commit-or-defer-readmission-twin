"""Summaries of 12_additional_checks.py over the repeated splits (Tables 6 and 7).
Reads the per-seed files k_auc_*seedN.csv and k_pol_*seedN.csv, and writes k_*_auc.csv and k_*_policy.csv."""
from common import *
import glob
from scipy import stats


def nb(d, ratio=0.25):
    d = np.asarray(d); k = len(d); s = np.sqrt((1 / k + ratio) * d.var(ddof=1))
    return d.mean(), 2 * stats.t.sf(abs(d.mean() / s), k - 1), int((d > 0).sum())


rd = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/{p}[0-9]*.csv'))])
for m in ('', 'second_', 'small_'):
    A, P = rd(f'k_auc_{m}seed'), rd(f'k_pol_{m}seed')
    A.to_csv(f'{OUT}/k_{m or "first_"}auc.csv', index=False); P.to_csv(f'{OUT}/k_{m or "first_"}policy.csv', index=False)
    print('=====', m or 'first', A.seed.nunique(), 'splits  n', A.n.iloc[0], 'events', A.events.iloc[0])
    print(A.groupby('model')[['roc', 'pr', 'cap10']].agg(['mean', 'std']).round(4).to_string())
    W = A.pivot(index='seed', columns='model')
    for a, b in (('p3', 'p3_none'), ('p3_home', 'p3_none'), ('p3', 'p3_home'), ('pD', 'p2'), ('pD_home', 'p2'), ('p2', 'p2s')):
        for k in ('roc', 'pr', 'cap10'):
            print(f'  {a}-{b} {k}: %.4f p=%.3g wins %d' % nb(W[k][a] - W[k][b]))
    P['over'] = P.regret > P.alpha; P['xover'] = P.extra > 0.05
    g = P.groupby(['alpha', 'rule'])
    T = g[['early', 'early_clear', 'early_alert', 'recall', 'recall3', 'regret', 'extra', 'alerts', 'alerts3', 'nb', 'nb3', 'gap']].mean() * 100
    T['regret_sd'] = g.regret.std() * 100; T['early_sd'] = g.early.std() * 100; T['regret_max'] = g.regret.max() * 100
    T['over'] = g.over.sum(); T['xover'] = g.xover.sum()
    print(T.round(2).to_string())
    for a in (0.02, 0.05):
        q = P[P.alpha == a].pivot(index='seed', columns='rule', values='early') * 100
        for x, y in (('staged proj', 'staged p2'), ('staged flip', 'staged p2'), ('staged direct_mean', 'staged p2'), ('staged direct_flag', 'staged p2'),
                     ('staged proj_marg', 'staged p2'), ('staged proj', 'staged direct_mean'), ('staged proj', 'staged direct_flag'), ('staged proj', 'staged proj_marg'), ('staged proj', 'staged flip'),
                     ('home-coded proj', 'home-coded p2'), ('strict proj_s', 'strict p2s'), ('admission proj_0', 'admission p0'),
                     ('staged proj', 'Ringel, our two losses'), ('staged proj', 'Ringel marginal gap'), ('staged p2', 'Ringel, our two losses')):
            print(f'  a={a} {x} - {y}: %.2f p=%.3g wins %d' % nb(q[x] - q[y]))
