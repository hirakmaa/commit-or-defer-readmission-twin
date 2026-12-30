"""LACE index from the three UCI diagnoses with the comorbidity weights of van Walraven et al. (CMAJ 2010).
The notebook (cell 194) supplies the Quan ICD-9-CM condition definitions; its version uses the original
Charlson weights. Here only the weights change. Run from the folder that holds diabetic_data.csv."""

from common import *
import itertools
from ladder_metrics import boot_ci

cell = ''.join(
    json.load(open(REPO + '/notebooks/digital-twin-v7-reproducible.ipynb'))['cells'][194]['source']
)
fn = cell[cell.index('def quan_charlson_icd9') : cell.index('def _icd9_grp')]
head, _ = fn.split('    return int(', 1)
ns = {'pd': pd}
exec(
    head.replace('quan_charlson_icd9', 'conditions')
    + "    return dict(mi=mi,chf=chf,pvd=pvd,cevd=cevd,dem=dem,copd=copd,rheum=rheum,pud=pud,msld=msld,mld=mld,dm_comp=dm_comp,dm_unc=dm_unc,hemi=hemi,renal=renal,mets=mets,malig=malig,aids=aids)\n",
    ns,
)
# van Walraven et al. do not list renal disease separately; later scoring sheets give it 2 or 4 points, so 0 to 4 are all reported.
VW = dict(
    mi=1,
    cevd=1,
    pvd=1,
    dm_unc=1,
    chf=2,
    dm_comp=2,
    copd=2,
    mld=2,
    malig=2,
    dem=3,
    rheum=3,
    aids=4,
    msld=4,
    mets=6,
    pud=0,
    hemi=0,
)
SAVED = json.load(open(REPO + '/tables_v8/v8_lace_vw_complete.json'))


def cohort():
    d = pd.read_csv('diabetic_data.csv', low_memory=False).replace('?', np.nan)
    d = d[d.gender.isin(['Male', 'Female'])].sort_values('encounter_id').drop_duplicates('patient_nbr')
    d = d[~d.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])].reset_index(drop=True)
    d['y'] = (d.readmitted == '<30').astype(int)
    return d


def lace(d, F, w):
    c = sum(F[k].astype(int) * v for k, v in w.items())
    C = np.where(c >= 4, 5, c)
    t = d.time_in_hospital
    L = np.select([t <= 1, t == 2, t == 3, t <= 6, t <= 13], [1, 2, 3, 4, 5], 7)
    return L + (d.admission_type_id == 1) * 3 + C + np.minimum(d.number_emergency, 4)


if __name__ == '__main__':
    from sklearn.model_selection import train_test_split

    d = cohort()
    F = pd.DataFrame(
        [ns['conditions'](*r) for r in d[['diag_1', 'diag_2', 'diag_3']].itertuples(index=False)]
    )
    tr, te = train_test_split(np.arange(len(d)), test_size=0.2, stratify=d.y, random_state=42)
    y = d.y.values
    rows = []
    print(
        'n',
        len(d),
        'test events',
        y[te].sum(),
        'saved',
        SAVED['roc'],
        SAVED['pr'],
        SAVED['brier'],
        SAVED['slope'],
    )
    for name, w in {
        'renal 0': {**VW, 'renal': 0},
        'renal 2': {**VW, 'renal': 2},
        'renal 4': {**VW, 'renal': 4},
        'renal 1': {**VW, 'renal': 1},
        'renal 3': {**VW, 'renal': 3},
        'Charlson (check: .5523/.1042)': dict(
            mi=1,
            chf=1,
            pvd=1,
            cevd=1,
            dem=1,
            copd=1,
            rheum=1,
            pud=1,
            mld=1,
            dm_unc=1,
            dm_comp=2,
            hemi=2,
            renal=2,
            malig=2,
            msld=3,
            mets=6,
            aids=6,
        ),
    }.items():
        s = np.asarray(lace(d, F, w)).astype(float)
        m = LogisticRegression(C=1e9, max_iter=1000).fit(s[tr, None], y[tr])
        p = m.predict_proba(s[te, None])[:, 1]
        r = (
            name,
            roc_auc_score(y[te], s[te]),
            average_precision_score(y[te], s[te]),
            brier_score_loss(y[te], p),
        )
        rows.append(r)
        print(r)
        if name == 'renal 2' or abs(r[1] - SAVED['roc']) < 1e-9:
            print('  CI', boot_ci(y[te], p, roc_auc_score), boot_ci(y[te], p, average_precision_score))
    pd.DataFrame(rows, columns=['weights', 'roc', 'pr', 'brier']).to_csv(OUT + '/h_lace.csv', index=False)
    # readmitted patients found per 1,000 discharges at exactly matched alert volume, ties broken at random (200 draws)
    s = np.asarray(lace(d, F, {**VW, 'renal': 2})).astype(float)[te]
    g = np.random.default_rng(42)
    n = len(te)
    for cap in (0.1, 0.2, 0.3):
        k = round(cap * n)
        print(
            'alerts per 1,000:',
            int(cap * 1000),
            'found:',
            round(
                np.mean([y[te][np.lexsort((g.random(n), -s))[:k]].sum() for _ in range(200)]) / n * 1000, 1
            ),
        )
