"""How much the LACE baseline depends on diagnosis codes that UCI stores without decimals.

UCI keeps decimals almost only for diabetes (250.x) and drops leading zeros, so rules such as 425.4 or 070.6
in the Quan definitions never match. Here those rules are matched on the whole-number code instead, which can also
include some patients who do not have the condition. Run from the folder that holds diabetic_data.csv."""

from common import *
import importlib
from sklearn.model_selection import train_test_split

base = importlib.import_module('08_lace_baseline')
WHOLE = dict(
    chf=['398', '402', '404', '425'],
    pvd=['443', '447', '557'],
    dem=['294', '331'],
    copd=['416', '506', '508'],
    rheum=['446'],
    msld=['456', '572'],
    mld=['70', '573'],
    renal=['403', '404', '588'],
    hemi=['334'],
)

d = base.cohort()
D = d[['diag_1', 'diag_2', 'diag_3']]
F = pd.DataFrame([base.ns['conditions'](*r) for r in D.itertuples(index=False)]).astype(bool)
G = F.copy()
for k, codes in WHOLE.items():
    G[k] = F[k] | D.isin(codes).any(axis=1)
G['mld'] &= ~G['msld']

y = d.y.values
_, te = train_test_split(np.arange(len(d)), test_size=0.2, stratify=y, random_state=42)
rows = []
for name, X in (('as published', F), ('whole-number codes', G)):
    for renal in (0, 2, 4):
        s = np.asarray(base.lace(d, X, {**base.VW, 'renal': renal})).astype(float)[te]
        rows.append((name, renal, roc_auc_score(y[te], s), average_precision_score(y[te], s)))
r = pd.DataFrame(rows, columns=['matching', 'renal_points', 'roc', 'pr'])
r.to_csv(OUT + '/j_lace_codes.csv', index=False)
print(r.round(4).to_string(index=False))
print('patients with a newly matched condition:', int((G & ~F).any(axis=1).sum()), 'of', len(d))
