"""Reproduce the four-stage LightGBM ladder (Table 4)."""

from common import *

ns = prep(False)
X, Xt, y, yt = ns['X_tr'], ns['X_te'], ns['y_tr'], ns['y_te']
C = {k: ns[k + '_COLS'] for k in ('T0', 'T1', 'T2', 'T3')}
r = []
for t in C:
    m = Platt(lambda: lgbm(t, 4)).fit(X[C[t]], y)
    p = m.p(Xt[C[t]])
    r.append((t, len(C[t]), roc_auc_score(yt, p), average_precision_score(yt, p), brier_score_loss(yt, p)))
    print(r[-1], flush=True)
pd.DataFrame(r, columns=['tier', 'cols', 'roc', 'pr', 'brier']).to_csv(OUT + '/a_repro.csv', index=False)
