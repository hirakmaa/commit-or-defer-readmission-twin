"""final statistics of the primary policy (staged, forward mean) on the strat split + pooled seeds"""

from common import *
from twin_rule import *

ST = [('p0', 'p0', 0.3), ('proj', 'proj', 0.7)]
PT = [('p0', 'p0', 0.3), ('p2', 'p2', 0.7)]
D = lambda x: {k: x[k].values for k in ('y', 'p0', 'p2', 'p3', 'proj')}
tag = sys.argv[1] if len(sys.argv) > 1 else 'strat'
R = pd.read_pickle(f'{OUT}/b_{tag}.pkl')
J = json.load(open(f'{OUT}/b_{tag}.json'))
ca, te = R[R.part == 'cal'], R[R.part == 'test']
out = {}
rows = []
for cap in (10, 20, 30):
    t = J['th'][f'p3@{cap}']
    for a in (0.02, 0.05):
        c = D(te)
        lam = calibrate(D(ca), ST, t, a, 0.05)
        sg, al, a3 = apply(c, ST, lam, t)
        r = report(c, sg, al, a3, t)
        y = c['y']
        n = len(y)
        k = int(al.sum())
        o = np.argsort(-c['p3'], kind='stable')[:k]
        m3 = np.zeros(n, bool)
        m3[o] = 1
        g = np.random.default_rng(0)
        B = []
        for _ in range(1000):
            i = g.integers(0, n, n)
            q = y[i] == 1
            w = t / (1 - t)
            B.append(
                (
                    al[i][q].mean() - a3[i][q].mean(),
                    al[i].mean() - a3[i].mean(),
                    al[i][q].mean() - m3[i][q].mean(),
                    ((al[i] & q).mean() - (al[i] & ~q).mean() * w)
                    - ((a3[i] & q).mean() - (a3[i] & ~q).mean() * w),
                    (sg[i] < 3).mean(),
                    al[i][q].mean(),
                )
            )
        q = np.percentile(B, [2.5, 97.5], axis=0)
        rows.append(
            dict(
                cap=cap,
                alpha=a,
                t=t,
                lam=[tuple(map(float, x)) for x in lam],
                s0=(sg == 0).mean(),
                s2=(sg == 1).mean(),
                **r,
                recall_matched3=m3[y == 1].mean(),
                **{
                    f'{nm}_ci': [round(float(q[0, j]), 4), round(float(q[1, j]), 4)]
                    for j, nm in enumerate(['dRecall', 'dAlert', 'dRecallMatched', 'dNB', 'early', 'recall'])
                },
            )
        )
        if cap == 30 and a == 0.05:
            T = te.copy()
            T['stage'] = sg
            T['al'] = al
            T['a3'] = a3
            T.to_pickle(f'{OUT}/e_{tag}_primary.pkl')
            gr = []
            T['ageg'] = pd.cut(T.age, [0, 40, 60, 70, 100], right=False).astype(str)
            for col in ('race', 'ageg', 'sex'):
                for v, s in T.groupby(col):
                    p = s[s.y == 1]
                    x = int((p.a3 & ~p.al).sum())
                    gr.append(
                        (
                            col,
                            v,
                            len(s),
                            len(p),
                            (s.stage < 3).mean(),
                            p.al.mean(),
                            p.a3.mean(),
                            x / len(p),
                            s.al.mean(),
                            s.a3.mean(),
                        )
                    )
            pd.DataFrame(
                gr, columns='attr group n events early recall recall3 regret alerts alerts3'.split()
            ).to_csv(f'{OUT}/e_{tag}_groups.csv', index=False)
E_ = pd.DataFrame(rows)
E_.to_json(f'{OUT}/e_{tag}.json', orient='records', indent=1)
if tag == 'strat':
    pd.set_option('display.width', 250)
    print(E_.T.to_string())
    print(pd.read_csv(f'{OUT}/e_{tag}_groups.csv').round(3).to_string())
