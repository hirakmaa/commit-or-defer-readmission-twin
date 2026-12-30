"""Fit twin components on the proper-training split; save scores for calibration+test. arg: strat|shift|seedN"""

from common import *
from sklearn.model_selection import train_test_split

mode = sys.argv[1]
NJ = int(os.environ.get('NJ', '2'))
FAM = os.environ.get('FAM', 'lgbm')
tag = mode + ('' if FAM == 'lgbm' else '_lr')
ns = prep()
A = pd.concat([ns['X_tr'], ns['X_te']])
Y = pd.concat([ns['y_tr'], ns['y_te']])
idx = np.r_[ns['tr_idx'], ns['te_idx']]
A.index = idx
Y.index = idx
C = {k: ns[k + '_COLS'] for k in ('T0', 'T2', 'T3')}
raw = ns['df'].reset_index(drop=True)
if mode == 'shift':  # cohort is sorted by encounter_id: earliest 80% / latest 20%
    n = len(raw)
    dev = np.arange(int(0.8 * n))
    te = np.arange(int(0.8 * n), n)
elif mode.startswith('seed'):
    dev, te = train_test_split(
        np.arange(len(raw)), test_size=0.2, stratify=Y.loc[np.arange(len(raw))], random_state=int(mode[4:])
    )
else:
    dev, te = ns['tr_idx'], ns['te_idx']
pt, cal = train_test_split(dev, test_size=0.2, stratify=Y.loc[dev], random_state=7)
hold = np.r_[cal, te]
D = 'discharge_disposition_id'
y = Y.loc[pt]
R = pd.DataFrame({'id': hold, 'y': Y.loc[hold].values, 'part': ['cal'] * len(cal) + ['test'] * len(te)})
oof = {}


def build(cols, bp):
    if FAM == 'lgbm':
        return lambda: lgbm(bp, NJ)
    from sklearn.pipeline import make_pipeline
    from sklearn.compose import make_column_transformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    nom = [c for c in ('admission_type_id', 'admission_source_id', D) if c in cols]
    num = [c for c in cols if c not in nom]
    return lambda: make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown='ignore', min_frequency=20), nom), (StandardScaler(), num)
        ),
        LogisticRegression(C=0.1, max_iter=1000),
    )


def fit(nm, cols, bp):
    m = Platt(build(cols, bp)).fit(A.loc[pt, cols], y)
    oof[nm] = m.oof
    R[nm] = m.p(A.loc[hold, cols])
    return m


fit('p0', C['T0'], 'T0')
fit('p2', C['T2'], 'T2')
fit('p3', C['T3'], 'T3')
g = fit('pD', C['T2'] + [D], 'T3')  # discharge map: T2 state + disposition
# disposition forecaster  pi(d | x_T2)
d = A.loc[pt, D]
vc = d.value_counts()
keep = sorted(vc[vc >= max(100, 0.002 * len(d))].index)
other = int(vc[~vc.index.isin(keep)].index[0]) if (~vc.index.isin(keep)).any() else None
lab = d.where(d.isin(keep), -1)
L = sorted(lab.unique())
pi = LGBMClassifier(
    n_estimators=120,
    num_leaves=15,
    learning_rate=0.05,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=5,
    verbose=-1,
    random_state=42,
    n_jobs=NJ,
).fit(A.loc[pt, C['T2']], lab)
P = pi.predict_proba(A.loc[hold, C['T2']])
L = list(pi.classes_)
G = np.zeros_like(P)
H = A.loc[hold, C['T2'] + [D]].copy()
for j, l in enumerate(L):
    H[D] = other if l == -1 else l
    G[:, j] = g.p(H)
R['proj'] = (P * G).sum(1)
R['sd'] = np.sqrt((P * (G - R['proj'].values[:, None]) ** 2).sum(1))
q = 0.30
th = {
    k: float(np.quantile(v, 1 - c))
    for c in (0.1, 0.2, 0.3)
    for k, v in [
        (f'p3@{int(c*100)}', oof['p3']),
        (f'pD@{int(c*100)}', oof['pD']),
        (f'p2@{int(c*100)}', oof['p2']),
        (f'p0@{int(c*100)}', oof['p0']),
    ]
}
for c in (10, 20, 30):
    R[f'flip{c}'] = (P * (G > th[f'pD@{c}'])).sum(1)
R['disp'] = A.loc[hold, D].values
R['age'] = raw.loc[hold, 'age_numeric'].values
R['race'] = raw.loc[hold, 'race'].fillna('Missing').values
R['sex'] = raw.loc[hold, 'gender'].values
R['los'] = raw.loc[hold, 'time_in_hospital'].values
la = A.loc[hold, D]
la = la.where(la.isin(keep), -1).values
bh = LogisticRegression
base = np.array([(lab == l).mean() for l in L])
idxl = np.array([L.index(v) for v in la])
json.dump(
    {
        'th': th,
        'labels': [int(x) for x in L],
        'disp_logloss': float(-np.log(np.clip(P[np.arange(len(P)), idxl], 1e-9, 1)).mean()),
        'disp_logloss_marginal': float(-np.log(base[idxl]).mean()),
        'home_auc': float(roc_auc_score(la == 1, P[:, L.index(1)])),
        'n_pt': len(pt),
        'n_cal': len(cal),
        'n_te': len(te),
    },
    open(f'{OUT}/b_{tag}.json', 'w'),
    indent=1,
)
R.to_pickle(f'{OUT}/b_{tag}.pkl')
np.savez(f'{OUT}/b_{tag}_proj.npz', P=P, G=G)
t = R[R.part == 'test']
for k in ('p0', 'p2', 'proj', 'p3', 'pD'):
    print(tag, k, round(roc_auc_score(t.y, t[k]), 4), round(average_precision_score(t.y, t[k]), 4))
