"""Same-dataset benchmark on ALL encounters, patient-grouped 5-fold CV; with/without carried-over patient state."""

from common import *
import io, contextlib
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

src = open(HERE + '/ladder_prep.py').read()
assert 'df = df_orderB.copy()' in src
src = src.replace('df = df_orderB.copy()', 'df = df_g.reset_index(drop=True).copy()')
ns = {'__name__': 'p'}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, 'p', 'exec'), ns)
A = pd.concat([ns['X_tr'], ns['X_te']])
A.index = np.r_[ns['tr_idx'], ns['te_idx']]
A = A.sort_index()
raw = ns['df_g'].reset_index(drop=True)
y = (raw.readmitted == '<30').astype(int).values
g = raw.patient_nbr.values
# carried-over state: only facts known when the current encounter opens (earlier encounters of the same patient)
G = raw.groupby('patient_nbr')
M = pd.DataFrame(index=raw.index)
M['n_prev'] = G.cumcount()
pr = G.readmitted.shift(1)
M['prev_lt30'] = (pr == '<30').astype(int)
M['prev_gt30'] = (pr == '>30').astype(int)
l = (raw.readmitted == '<30').astype(int)
M['cum_lt30'] = l.groupby(raw.patient_nbr).cumsum() - l
for c in (
    'time_in_hospital',
    'num_medications',
    'number_diagnoses',
    'discharge_disposition_id',
    'number_inpatient',
):
    M['prev_' + c] = G[c].shift(1).fillna(-1)
M['d_inpat'] = raw.number_inpatient - M.prev_number_inpatient.where(M.n_prev > 0, raw.number_inpatient)
dh = raw.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21]).values
C3 = ns['T3_COLS']
C2 = ns['T2_COLS']
C0 = ns['T0_COLS']
res = []
np.random.seed(0)


def cv(name, X, mask, grouped=True):
    i = np.flatnonzero(mask)
    p = np.zeros(len(i))
    f = []
    sp = (
        StratifiedGroupKFold(5, shuffle=True, random_state=42).split(i, y[i], g[i])
        if grouped
        else StratifiedKFold(5, shuffle=True, random_state=42).split(i, y[i])
    )
    for a, b in sp:
        m = LGBMClassifier(**{**BP['T3'], 'n_estimators': 350, 'n_jobs': 2}).fit(X.iloc[i[a]], y[i[a]])
        p[b] = m.predict_proba(X.iloc[i[b]])[:, 1]
        f.append((roc_auc_score(y[i[b]], p[b]), average_precision_score(y[i[b]], p[b])))
    f = np.array(f)
    u = np.unique(g[i], return_inverse=True)[1]
    r = np.random.default_rng(0)
    bs = []
    for _ in range(200):
        w = np.bincount(r.integers(0, u.max() + 1, u.max() + 1), minlength=u.max() + 1)[u]
        bs.append(
            (roc_auc_score(y[i], p, sample_weight=w), average_precision_score(y[i], p, sample_weight=w))
        )
    q = np.percentile(bs, [2.5, 97.5], axis=0)
    d = dict(
        name=name,
        n=len(i),
        prev=y[i].mean(),
        roc=roc_auc_score(y[i], p),
        roc_lo=q[0, 0],
        roc_hi=q[1, 0],
        pr=average_precision_score(y[i], p),
        pr_lo=q[0, 1],
        pr_hi=q[1, 1],
        fold_roc=f[:, 0].mean(),
        fold_pr=f[:, 1].mean(),
        brier=brier_score_loss(y[i], p),
    )
    res.append(d)
    print({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in d.items()}, flush=True)


al = np.ones(len(y), bool)
XM = pd.concat([A, M], axis=1)
cv('all enc, T3, grouped', A[C3], al)
cv('all enc, T3, encounter-level', A[C3], al, False)
cv('all enc, T3+memory, grouped', XM[C3 + list(M)], al)
cv('surviving, T3, grouped', A[C3], ~dh)
cv('surviving, T3+memory, grouped', XM[C3 + list(M)], ~dh)
cv('surviving, T2, grouped', A[C2], ~dh)
cv('surviving, T2+memory, grouped', XM[C2 + list(M)], ~dh)
cv('surviving, T0, grouped', A[C0], ~dh)
cv('surviving, T0+memory, grouped', XM[C0 + list(M)], ~dh)
pd.DataFrame(res).to_csv(OUT + '/d_bench.csv', index=False)
