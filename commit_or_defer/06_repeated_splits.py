"""Twenty repeated splits: Table 5, Fig. 6a and the corrected t tests."""

from common import *
from twin_rule import *
import glob

D = lambda x: {k: x[k].values for k in ('y', 'p0', 'p2', 'p3', 'proj')}
S = {
    'staged, forward': [('p0', 'p0', 0.3), ('proj', 'proj', 0.7)],
    'staged, point': [('p0', 'p0', 0.3), ('p2', 'p2', 0.7)],
    'T2 only, forward': [('proj', 'proj', 1)],
    'T2 only, point': [('p2', 'p2', 1)],
}
auc = []
pol = []
for f in sorted(glob.glob(OUT + '/b_seed*[0-9].pkl')):
    k = int(re.findall(r'seed(\d+)', f)[0])
    R = pd.read_pickle(f)
    J = json.load(open(f[:-3] + 'json'))
    t = J['th']['p3@30']
    ca, te = R[R.part == 'cal'], R[R.part == 'test']
    for m in ('p0', 'p2', 'proj', 'p3', 'pD'):
        auc.append((k, m, roc_auc_score(te.y, te[m]), average_precision_score(te.y, te[m])))
    for nm, st in S.items():
        for a in (0.01, 0.02, 0.03, 0.05, 0.075, 0.1):
            r = report(D(te), *apply(D(te), st, calibrate(D(ca), st, t, a, 0.05), t), t)
            pol.append(dict(seed=k, rule=nm, alpha=a, **r))
A = pd.DataFrame(auc, columns='seed model roc pr'.split())
P = pd.DataFrame(pol)
A.to_csv(OUT + '/f_auc.csv', index=False)
P.to_csv(OUT + '/f_policy.csv', index=False)
from scipy import stats


def nb(d, ratio=0.25):
    d = np.asarray(d)
    k = len(d)
    s = np.sqrt((1 / k + ratio) * d.var(ddof=1))
    T = d.mean() / s
    return d.mean(), s, 2 * stats.t.sf(abs(T), k - 1)


print(A.seed.nunique(), 'splits')
print(A.groupby('model')[['roc', 'pr']].agg(['mean', 'std']).round(4))
W = A.pivot(index='seed', columns='model')
for a, b in (('proj', 'p2'), ('p2', 'p0'), ('p3', 'p2'), ('p3', 'pD')):
    for m in ('roc', 'pr'):
        d = W[m][a] - W[m][b]
        x = nb(d)
        print(a, '-', b, m, 'mean %.4f corrected-se %.4f p=%.3g wins %d' % (*x, (d > 0).sum()))
print(
    P.groupby(['rule', 'alpha'])[
        [
            'early',
            'early_clear',
            'early_alert',
            'recall',
            'recall3',
            'regret',
            'extra',
            'alerts',
            'alerts3',
            'nb',
            'nb3',
        ]
    ]
    .mean()
    .round(4)
    .to_string()
)
print(
    P.groupby(['rule', 'alpha'])[['early', 'recall', 'regret', 'extra', 'alerts']].std().round(4).to_string()
)
for a in (0.02, 0.05):
    q = P[P.alpha == a].pivot(index='seed', columns='rule')
    d = q['early']['staged, forward'] - q['early']['staged, point']
    print('early gain fwd-point staged', a, nb(d), (d > 0).sum())
    d = q['early']['T2 only, forward'] - q['early']['T2 only, point']
    print('  T2', nb(d), (d > 0).sum())
