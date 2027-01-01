"""Additional checks (Tables 6 and 7): disposition coding, stricter stages, projection ablation, risk-controlled early-stopping baseline.
Usage: 12_additional_checks.py seedN [second|small]
second = each patient's second stay instead of the first; small = first stays, sampled down to the size of 'second'"""

from common import *
from twin_rule import *
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
from scipy.stats import binom
import io, contextlib

seed = int(sys.argv[1][4:])
mode = sys.argv[2] if len(sys.argv) > 2 else ''
second = mode != ''
NJ = int(os.environ.get('NJ', '1'))
if second:
    src = open(HERE + '/ladder_prep.py').read()
    a = 'df = df_orderB.copy()'
    assert a in src
    src = src.replace(a, "_s = df_g[~df_g['discharge_disposition_id'].isin(DEAD_HOSPICE)].copy()\n"
        "_k = df_g.groupby('patient_nbr').cumcount().loc[_s.index]\n_2 = _s[_k == 1].reset_index(drop=True)\n"
        + ('df = _2.copy()' if mode == 'second' else f'df = df_orderB.sample(len(_2), random_state={seed}).reset_index(drop=True)'))
    ns = {'__name__': 'p'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, 'p', 'exec'), ns)
else:
    ns = prep()
A = pd.concat([ns['X_tr'], ns['X_te']])
Y = pd.concat([ns['y_tr'], ns['y_te']])
A.index = Y.index = np.r_[ns['tr_idx'], ns['te_idx']]
C0, C2, C3 = ns['T0_COLS'], ns['T2_COLS'], ns['T3_COLS']
D = 'discharge_disposition_id'
A['home'] = A[D].isin([1, 6, 8]).astype(int)
A['d_const'] = 0
# whole-stay totals or end-of-stay facts that T2 uses
TOT = ['num_medications', 'polypharmacy', 'risk_score', 'number_diagnoses', 'change', 'med_changes',
       'med_intensified', 'med_reduced', 'insulin_change']
C2s = [c for c in C2 if c not in TOT]
N = np.arange(len(Y))
dev, te = train_test_split(N, test_size=0.2, stratify=Y.loc[N], random_state=seed)
pt, cal = train_test_split(dev, test_size=0.2, stratify=Y.loc[dev], random_state=7)
hold = np.r_[cal, te]
nc = len(cal)
y = Y.loc[pt]
yh = Y.loc[hold].values
S, O = {}, {}


def fit(nm, cols, bp):
    m = Platt(lambda: lgbm(bp, NJ)).fit(A.loc[pt, cols], y)
    O[nm], S[nm] = m.oof, m.p(A.loc[hold, cols])
    return m


def project(nm, cols, m, dcol):
    """forecast dcol from cols, average the discharge map m over the forecast"""
    d = A.loc[pt, dcol]
    vc = d.value_counts()
    keep = sorted(vc[vc >= max(100, 0.002 * len(d))].index)
    oth = vc[~vc.index.isin(keep)]
    lab = d.where(d.isin(keep), -1)
    f = LGBMClassifier(n_estimators=120, num_leaves=15, learning_rate=0.05, min_child_samples=50, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, verbose=-1, random_state=42, n_jobs=NJ)
    f.fit(A.loc[pt, cols], lab)
    P = f.predict_proba(A.loc[hold, cols])
    G = np.zeros_like(P)
    H = A.loc[hold, cols + [dcol]].copy()
    for j, l in enumerate(f.classes_):
        H[dcol] = int(oth.index[0]) if l == -1 else l
        G[:, j] = m.p(H)
    S[nm] = (P * G).sum(1)
    return P, G, np.array([(lab == l).mean() for l in f.classes_])


fit('p0', C0, 'T0')
fit('p2', C2, 'T2')
fit('p3', C3, 'T3')
gD = fit('pD', C2 + [D], 'T3')
P, G, base = project('proj', C2, gD, D)
t = {k: float(np.quantile(O[k], 0.7)) for k in O}
S['flip'] = (P * (G > t['pD'])).sum(1)
S['proj_marg'] = G @ base  # same destination mix for everyone
# direct route, no destination forecast: learn the discharge score (or the discharge flag) from T2
kw = {**BP['T2'], 'n_jobs': NJ}
S['direct_mean'] = LGBMRegressor(**kw).fit(A.loc[pt, C2], O['p3']).predict(A.loc[hold, C2])
S['direct_flag'] = LGBMClassifier(**kw).fit(A.loc[pt, C2], O['p3'] > t['p3']).predict_proba(A.loc[hold, C2])[:, 1]
# coding of the destination
noD = [c for c in C3 if c != D]
fit('p3_none', noD, 'T3')
fit('p3_home', noD + ['home'], 'T3')
t['p3_home'] = float(np.quantile(O['p3_home'], 0.7))
project('proj_home', C2, fit('pD_home', C2 + ['home'], 'T3'), 'home')
# stricter stages
fit('p2s', C2s, 'T2')
project('proj_s', C2s, fit('pDs', C2s + [D], 'T3'), D)
project('proj_0', C0, fit('pD0', C0 + [D], 'T3'), D)

c = {k: v[:nc] for k, v in S.items()}
e = {k: v[nc:] for k, v in S.items()}
c['y'], e['y'] = yh[:nc], yh[nc:]
auc = []
for k in S:
    o = np.argsort(-e[k])[: int(round(0.1 * len(te)))]
    auc.append(dict(seed=seed, model=k, roc=roc_auc_score(e['y'], e[k]), pr=average_precision_score(e['y'], e[k]),
                    cap10=e['y'][o].sum() / e['y'].sum()))
pol = []


def run(nm, st, ref='p3'):
    cc, ee = {**c, 'p3': c[ref]}, {**e, 'p3': e[ref]}
    for a in (0.02, 0.05):
        r = report(ee, *apply(ee, st, calibrate(cc, st, t[ref], a, 0.05), t[ref]), t[ref])
        pol.append(dict(seed=seed, rule=nm, alpha=a, **r))


def two(s):
    return [('p0', 'p0', 0.3), (s, s, 0.7)]


for s in ('p2', 'proj', 'flip', 'proj_marg', 'direct_mean', 'direct_flag'):
    run('staged ' + s, two(s))
    run('single ' + s, [(s, s, 1)])
run('home-coded p2', two('p2'), 'p3_home')
run('home-coded proj', two('proj_home'), 'p3_home')
run('strict p2s', two('p2s'))
run('strict proj_s', two('proj_s'))
run('admission p0', [('p0', 'p0', 1)])
run('admission proj_0', [('proj_0', 'proj_0', 1)])


# Early stopping with accuracy-gap control (Ringel et al. 2024): learn-then-test, fixed-sequence testing, delta=0.1.
# Stage label: score above that stage's 70% training quantile. Confidence: distance from it on the quantile scale.
def q(k, v):
    return np.searchsorted(np.sort(O[k]), v) / len(O[k])


def stop(z, lam):
    """lam: thresholds of stage T0 and T2"""
    n = len(z['y'])
    al3 = z['p3'] > t['p3']
    al, st = al3.copy(), np.full(n, 3)
    op = np.ones(n, bool)
    for j, (k, l) in enumerate(zip(('p0', 'p2'), lam)):
        u = q(k, z[k])
        s = op & (np.where(u > 0.7, (u - 0.7) / 0.3, (0.7 - u) / 0.7) >= l)
        al = np.where(s, u > 0.7, al)
        st[s] = j
        op &= ~s
    return st, al, al3


def losses(z, lam):
    st, al, al3 = stop(z, lam)
    yy = z['y'] == 1
    return st, ((al3 == yy) & (al != yy)), (al3 & ~al)[yy], (al & ~al3)[~al3]


grid = np.r_[np.linspace(1, 0, 201)]
pv = lambda x, a: binom.cdf(x.sum(), len(x), a) if len(x) else 0.0


def seq(pvalue, delta, start=0):
    best = 1.01
    for l in grid[start:]:
        if pvalue(l) > delta:
            break
        best = l
    return best


for a in (0.02, 0.05):
    l = seq(lambda l: pv(losses(c, (l, l))[1], a), 0.1)
    R = {'Ringel marginal gap': (l, l)}

    def cond(lam):
        st, g, _, _ = losses(c, lam)
        return pv(g[st < 3], a)

    # start where at least 300 calibration patients stop (chosen from scores only, labels unseen)
    go = next(i for i, l in enumerate(grid) if (stop(c, (l, 1.01))[0] < 3).sum() >= 300)
    l0 = seq(lambda l: cond((l, 1.01)), 0.05, go)
    R['Ringel conditional gap'] = (l0, seq(lambda l: cond((l0, l)), 0.05))

    def both(l):
        _, _, r, x = losses(c, (l, l))
        return max(pv(r, a), pv(x, 0.05))

    l = seq(both, 0.1)
    R['Ringel, our two losses'] = (l, l)
    for nm, lam in R.items():
        g = losses(e, lam)[1].mean()
        pol.append(dict(seed=seed, rule=nm, alpha=a, gap=g, **report(e, *stop(e, lam), t['p3'])))
tag = (mode + '_' if second else '') + f'seed{seed}'
pd.DataFrame(auc).assign(n=len(Y), events=int(Y.sum())).to_csv(f'{OUT}/k_auc_{tag}.csv', index=False)
pd.DataFrame(pol).to_csv(f'{OUT}/k_pol_{tag}.csv', index=False)
