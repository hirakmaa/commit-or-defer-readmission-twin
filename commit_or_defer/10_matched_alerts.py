"""Readmitted patients found per 1,000 discharges at matched alert volume (Table 9, except LACE, see 08)."""

import re
from common import *
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DRAWS = 100  # random tie-breaking
ns = prep()
X, Xt, y, yt = ns['X_tr'], ns['X_te'], ns['y_tr'], ns['y_te'].values
C = {k: ns[k + '_COLS'] for k in ('T0', 'T2', 'T3')}
NOMINAL = ['admission_type_id', 'admission_source_id', 'discharge_disposition_id']


def one_hot(cols, nominal, drop_first=False):
    a = pd.get_dummies(X[cols], columns=nominal, drop_first=drop_first, dtype=int)
    b = pd.get_dummies(Xt[cols], columns=nominal, drop_first=drop_first, dtype=int)
    return a, b.reindex(columns=a.columns, fill_value=0)


risk = {}
a, b = one_hot(['discharge_disposition_id'], ['discharge_disposition_id'])
risk['Destination only'] = LogisticRegression(C=1.0, max_iter=1000).fit(a, y).predict_proba(b)[:, 1]
for t in ('T0', 'T2', 'T3'):
    risk[f'{t} LightGBM'] = Platt(lambda: lgbm(t, 4)).fit(X[C[t]], y).p(Xt[C[t]])
a, b = one_hot(C['T3'], NOMINAL, True)
lr = Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(max_iter=2000, C=0.1, random_state=42))])
risk['T3 Logistic'] = CalibratedClassifierCV(lr, cv=5, method='isotonic').fit(a, y).predict_proba(b)[:, 1]

g = np.random.default_rng(42)
n = len(yt)
rows = []
for name, p in risk.items():
    row = {'model': name}
    for cap in (0.1, 0.2, 0.3):
        k = round(cap * n)
        hits = [yt[np.lexsort((g.random(n), -p))[:k]].sum() for _ in range(DRAWS)]
        row[int(cap * 1000)] = np.mean(hits) / n * 1000
    rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(OUT + '/i_matched_alerts.csv', index=False)
print(T.round(1).to_string(index=False))
