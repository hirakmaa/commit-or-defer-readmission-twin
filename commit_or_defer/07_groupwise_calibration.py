"""Pooled against group-wise calibration over 300 exchanges (Fig. 6c)."""

from common import *
from twin_rule import *

ST = [('p0', 'p0', 0.3), ('proj', 'proj', 0.7)]
R = pd.read_pickle(OUT + '/b_strat.pkl')
J = json.load(open(OUT + '/b_strat.json'))
t = J['th']['p3@30']
R['raceg'] = R.race.where(R.race.isin(['Caucasian', 'AfricanAmerican']), 'Other/missing')
R['ageg'] = pd.cut(R.age, [0, 60, 70, 100], right=False, labels=['<60', '60-69', '>=70']).astype(str)
A = {k: R[k].values for k in ('y', 'p0', 'proj', 'p3')}
n = len(R)
nc = (R.part == 'cal').sum()
g = np.random.default_rng(1)
out = []
for b in range(300):
    p = g.permutation(n)
    ci, ti = p[:nc], p[nc:]
    c = {k: v[ci] for k, v in A.items()}
    d = {k: v[ti] for k, v in A.items()}
    sg, al, a3 = apply(d, ST, calibrate(c, ST, t, 0.05, 0.05), t)
    for col in ('raceg', 'ageg'):
        G = R[col].values
        for v in np.unique(G):
            m = G[ti] == v
            mc = G[ci] == v
            dm = {k: x[m] for k, x in d.items()}
            r = report(dm, sg[m], al[m], a3[m], t)
            s2, a2, b2 = apply(dm, ST, calibrate({k: x[mc] for k, x in c.items()}, ST, t, 0.05, 0.05), t)
            q = report(dm, s2, a2, b2, t)
            out.append(
                (
                    col,
                    v,
                    r['regret'],
                    q['regret'],
                    r['extra'],
                    q['extra'],
                    r['early'],
                    q['early'],
                    r['recall3'],
                    r['recall'],
                    q['recall'],
                    int((A['y'][ci] == 1)[mc].sum()),
                )
            )
M = (
    pd.DataFrame(
        out,
        columns='attr group regret_pooled regret_group extra_pooled extra_group early_pooled early_group recall3 recall_pooled recall_group npos'.split(),
    )
    .groupby(['attr', 'group'])
    .mean()
)
M.to_csv(OUT + '/g_mondrian.csv')
print(M.round(3).to_string())
