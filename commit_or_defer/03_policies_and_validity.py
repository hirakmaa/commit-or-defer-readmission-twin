"""Policies on one split, unguarded rules, and the validity check of Proposition 1.
Usage: strat 300 | shift"""

from common import *
from twin_rule import *

mode = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 500
R = pd.read_pickle(f'{OUT}/b_{mode}.pkl')
J = json.load(open(f'{OUT}/b_{mode}.json'))
cap = 30
t3 = J['th'][f'p3@{cap}']
R['flip'] = R[f'flip{cap}']
R['hi'] = 0.0
rngs = np.random.default_rng(0)


def D(x):
    return {k: x[k].values for k in ('y', 'p0', 'p2', 'p3', 'proj', 'flip')}


S = {
    'T0+T2 point': [('p0', 'p0', 0.3), ('p2', 'p2', 0.7)],
    'T2 point': [('p2', 'p2', 1)],
    'T0 point': [('p0', 'p0', 1)],
    'T2 forward mean': [('proj', 'proj', 1)],
    'T2 forward flip': [('flip', 'flip', 1)],
    'T0+T2 forward mean': [('p0', 'p0', 0.3), ('proj', 'proj', 0.7)],
    'T0+T2 forward flip': [('p0', 'p0', 0.3), ('flip', 'flip', 0.7)],
}
cal, te = R[R.part == 'cal'], R[R.part == 'test']
rows = []
for nm, st in S.items():
    for a in (0.01, 0.02, 0.05, 0.10):
        for b in (0.02, 0.05):
            lam = calibrate(D(cal), st, t3, a, b)
            rows.append(
                dict(
                    rule=nm,
                    alpha=a,
                    beta=b,
                    lam=str(np.round(lam, 4).tolist()),
                    **report(D(te), *apply(D(te), st, lam, t3), t3),
                )
            )
T = pd.DataFrame(rows)
T.to_csv(f'{OUT}/c_{mode}_policy.csv', index=False)
# naive rules without guarantee
nv = []
for nm, sc in (('T2', "p2"), ('T0', 'p0')):
    tt = J['th'][f'{sc}@{cap}']
    d = D(te)
    al = d[sc] > tt
    al3 = d['p3'] > t3
    nv.append(dict(rule=f'decide all at {nm}', **report(d, np.zeros(len(al)), al, al3, t3)))
    c = D(te)
    st = np.where(c[sc] <= t3, 0, 3)
    al = np.where(st == 0, False, al3)
    nv.append(dict(rule=f'clear if {nm} risk<t', **report(d, st, al, al3, t3)))
pd.DataFrame(nv).to_csv(f'{OUT}/c_{mode}_naive.csv', index=False)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 30)
print(T[T.beta == 0.05].drop(columns='lam').round(3).to_string())
print(pd.DataFrame(nv).round(3).to_string())
# validity: re-split calibration/test pool B times (skip in shift mode)
if mode != 'shift':
    A = D(R)
    n = len(R)
    nc = len(cal)
    v = []
    for b in range(B):
        p = rngs.permutation(n)
        c = {k: x[p[:nc]] for k, x in A.items()}
        t = {k: x[p[nc:]] for k, x in A.items()}
        for nm in ('T0+T2 point', 'T2 point', 'T0+T2 forward mean'):
            for a in (0.01, 0.02, 0.05, 0.10):
                r = report(t, *apply(t, S[nm], calibrate(c, S[nm], t3, a, 0.05), t3), t3)
                v.append(
                    (
                        nm,
                        a,
                        r['regret'],
                        r['extra'],
                        r['early'],
                        r['recall'],
                        r['recall3'],
                        r['alerts'],
                        r['nb'],
                        r['nb3'],
                    )
                )
    V = pd.DataFrame(v, columns='rule alpha regret extra early recall recall3 alerts nb nb3'.split())
    V.to_pickle(f'{OUT}/c_{mode}_valid.pkl')
    print(V.groupby(['rule', 'alpha']).agg(['mean', 'std']).round(4).to_string())
