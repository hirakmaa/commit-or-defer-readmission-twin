"""Figures 3 to 9. Usage: projection policy ladder calib bench stages shift"""

from common import *
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

F = os.environ.get('FIGDIR', os.path.join(HERE, 'figures')).rstrip('/') + '/'
os.makedirs(F, exist_ok=True)
T6 = REPO + '/tables_v6/'
T7 = REPO + '/tables_v7/'
plt.rcParams.update(
    {
        'font.family': 'Liberation Sans',
        'font.size': 7.5,
        'axes.titlesize': 8,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#999',
        'axes.linewidth': 0.6,
        'xtick.color': '#444',
        'ytick.color': '#444',
        'axes.labelcolor': '#222',
        'grid.color': '#e6e6e6',
        'grid.linewidth': 0.5,
        'axes.axisbelow': True,
        'legend.frameon': False,
        'legend.fontsize': 7,
        'lines.linewidth': 1.6,
        'pdf.fonttype': 42,
    }
)
B, O, A_, G = '#257de0', '#f47230', '#00b894', '#8a8a8a'
INK = '#222'


def save(f, n):
    f.savefig(F + n + '.pdf', bbox_inches='tight', pad_inches=0.03)
    f.savefig(F + n + '.png', dpi=130, bbox_inches='tight')
    plt.close(f)


ci = lambda s: [float(x) for x in re.findall(r'[-+]?\d*\.\d+', s)]
which = sys.argv[1:]


def fig_projection():
    R = pd.read_pickle(OUT + '/b_strat.pkl')
    J = json.load(open(OUT + '/b_strat.json'))
    z = np.load(OUT + '/b_strat_proj.npz')
    t = J['th']['p3@30']
    names = {
        -1: 'Other',
        1: 'Home',
        2: 'Short-term hosp.',
        3: 'Skilled nursing',
        4: 'Intermediate care',
        5: 'Other inpatient',
        6: 'Home health',
        7: 'Left AMA',
        18: 'Not mapped',
        22: 'Rehabilitation',
        23: 'Long-term care',
        25: 'Not mapped',
    }
    te = np.flatnonzero((R.part == 'test').values)
    L = J['labels']
    S = pd.read_pickle(OUT + '/e_strat_primary.pkl')
    al = S.al.values
    st = S.stage.values
    f, ax = plt.subplots(1, 3, figsize=(7.16, 2.25), sharey=True)
    pick = [
        ('Cleared before discharge', (st == 1) & ~al & (R.sd.values[te] > 0.012)),
        ('Deferred to discharge', (st == 3) & (R.sd.values[te] > 0.03)),
        ('Alerted before discharge', (st == 1) & al & (R.sd.values[te] > 0.03)),
    ]
    for a, (ti, m) in zip(ax, pick):
        c = np.flatnonzero(m)
        med = np.median(R.proj.values[te][c])
        i = te[c[np.argmin(abs(R.proj.values[te][c] - med))]]
        P, Gd = z['P'][i], z['G'][i]
        k = np.argsort(-P)[:5]
        a.bar(range(5), Gd[k] * 100, width=0.62, color=[B] * 5, alpha=1)
        a.axhline(t * 100, color=INK, lw=0.8, ls=(0, (4, 2)))
        a.axhline(R.proj.values[i] * 100, color=O, lw=1.6)
        a.set_xticks(range(5), [f'{names[L[q]]} ({P[q]*100:.0f}%)' for q in k], rotation=35, ha='right')
        a.set_title(ti)
        a.grid(axis='y')
        print(ti, R.proj.values[i], R.p2.values[i], R.p3.values[i], R.disp.values[i])
    ax[0].set_ylabel('Projected discharge risk (%)')
    h = [
        plt.Rectangle((0, 0), 1, 1, color=B),
        plt.Line2D([], [], color=O),
        plt.Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2))),
    ]
    f.legend(
        h,
        [
            'Risk if discharged to this destination (forecast probability in brackets)',
            'Forward-projected risk',
            'Alert threshold (30% cap)',
        ],
        loc='upper center',
        ncol=3,
        bbox_to_anchor=(0.5, 1.09),
    )
    save(f, 'projection')


def fig_policy():
    P = pd.read_csv(OUT + '/f_policy.csv')
    V = pd.read_pickle(OUT + '/c_strat_valid.pkl')
    M = pd.read_csv(OUT + '/g_mondrian.csv')
    f, ax = plt.subplots(
        1, 3, figsize=(7.16, 2.5), gridspec_kw={'width_ratios': [1.1, 1, 1.15], 'wspace': 0.42}
    )
    a = ax[0]
    for nm, c, mk, lb in (
        ('staged, forward', B, 'o', 'Forward projection'),
        ('staged, point', O, 's', 'Same-stage risk score'),
    ):
        m = P[P.rule == nm].groupby('alpha')[['early', 'regret']].mean()
        a.plot(m.regret * 100, m.early * 100, color=c, marker=mk, ms=4.5, label=lb)
    a.set_xlabel('Recall lost by early clearing (pp)')
    a.set_ylabel('Resolved before discharge (%)')
    a.grid()
    a.legend(loc='lower right')
    a.set_title('(a) Early resolution vs. cost')
    a.set_ylim(20, 80)
    a = ax[1]
    q = V[V.rule == 'T0+T2 forward mean']
    al = sorted(q.alpha.unique())
    for x in al:
        v = q[q.alpha == x].regret * 100
        a.plot([x * 100] * 2, np.percentile(v, [2.5, 97.5]), color=B, lw=1.6)
        a.plot(x * 100, v.mean(), 'o', color=B, ms=5)
    a.plot([0, 11], [0, 11], color=INK, lw=0.8, ls=(0, (4, 2)))
    a.text(6.2, 7.6, 'limit α', rotation=38, fontsize=7)
    a.set_xlim(0, 11.5)
    a.set_ylim(0, 12)
    a.set_xlabel('Chosen limit α (pp)')
    a.set_ylabel('Realized recall loss (pp)')
    a.set_title('(b) Guarantee check')
    a.grid()
    a = ax[2]
    o = [
        ('ageg', '<60', 'Age <60'),
        ('ageg', '60-69', 'Age 60–69'),
        ('ageg', '>=70', 'Age ≥70'),
        ('raceg', 'Caucasian', 'Caucasian'),
        ('raceg', 'AfricanAmerican', 'African American'),
        ('raceg', 'Other/missing', 'Other/missing'),
    ]
    for i, (u, g, l) in enumerate(o[::-1]):
        r = M[(M.attr == u) & (M.group == g)].iloc[0]
        a.plot([r.regret_pooled * 100, r.regret_group * 100], [i, i], color='#ccc', lw=1.2, zorder=1)
        a.plot(r.regret_pooled * 100, i, 's', color=O, ms=5, label='Pooled' if i == 0 else None)
        a.plot(r.regret_group * 100, i, 'o', color=B, ms=5, label='Per group' if i == 0 else None)
    a.set_yticks(range(6), [x[2] for x in o[::-1]])
    a.axvline(5, color=INK, lw=0.8, ls=(0, (4, 2)))
    a.set_xlim(0, 9)
    a.set_ylim(-0.6, 6.4)
    a.set_xlabel('Realized recall loss (pp), α = 5')
    a.set_title('(c) Calibration by group')
    a.legend(
        loc='lower right',
        bbox_to_anchor=(1.02, 0.0),
        handletextpad=0.2,
        framealpha=1,
        frameon=True,
        edgecolor='none',
        fontsize=6.5,
    )
    a.set_ylim(-1.9, 5.6)
    a.grid(axis='x')
    save(f, 'policy')


def fig_ladder():
    d = pd.read_csv(T7 + 'v7_baselines_and_disposition_ablations.csv').set_index('Model')
    v8 = (0.1008, 0.0941, 0.1092)
    o = [
        ('LACE (3 dx)', None),
        ('Destination only', 'DischDisp-Only (LR OHE)'),
        ('T0 registration', 'T0 Registration LightGBM'),
        ('T2 in-stay', 'T2 In-Stay LightGBM'),
        ('T3 without destination', 'T3 minus DischDisp (LOS/Procs/Lab)'),
        ('T2 + destination', 'T2 + DischDisp Only'),
        ('T3 logistic regression', 'T3 Discharge LR (Nom-OHE, Iso)'),
        ('T3 LightGBM', 'T3 Discharge LightGBM (OOF-Platt)'),
    ]
    f, ax = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw={'wspace': 0.32})
    a = ax[0]
    for i, (l, k) in enumerate(o[::-1]):
        m, (lo, hi) = (v8[0], v8[1:]) if k is None else (d.loc[k, 'Test_PR'], ci(d.loc[k, 'PR_CI']))
        a.plot([lo, hi], [i, i], color=B, lw=1.6)
        a.plot(m, i, 'o', color=B, ms=5)
        a.text(0.212, i, f'{m+1e-9:.3f}', va='center', fontsize=7)
    a.set_yticks(range(8), [x[0] for x in o[::-1]])
    a.axvline(0.0897, color=INK, lw=0.8, ls=(0, (4, 2)))
    a.text(0.0885, 7.55, 'prevalence', fontsize=6.5, ha='left')
    a.set_xlim(0.082, 0.222)
    a.set_ylim(-0.6, 8.1)
    a.grid(axis='x')
    a.set_xlabel('Held-out PR-AUC (95% CI)')
    a.set_title('(a) Information ladder and ablations')
    s = pd.read_csv(T6 + 'phase2_cms_disposition_sensitivity.csv')
    a = ax[1]
    x = np.arange(4)
    a.bar(x - 0.19, s.T2_PR, 0.36, color=O, label='T2 in-stay')
    a.bar(x + 0.19, s.T3_PR, 0.36, color=B, label='T3 discharge')
    for i in range(4):
        a.text(i - 0.19, s.T2_PR[i] + 0.003, f'{s.T2_PR[i]+1e-9:.3f}', ha='center', fontsize=5.8)
        a.text(i + 0.19, s.T3_PR[i] + 0.003, f'{s.T3_PR[i]:.3f}', ha='center', fontsize=5.8)
    a.set_xticks(x, ['All', 'No AMA/\nacute transf.', 'No facility\ntransfer', 'Home\nonly'])
    a.set_ylim(0, 0.23)
    a.set_ylabel('Held-out PR-AUC')
    a.legend(ncol=2, loc='upper right')
    a.set_title('(b) Discharge gain by subcohort')
    a.grid(axis='y')
    save(f, 'ladder')


def fig_bench():
    d = pd.read_csv(OUT + '/d_bench.csv').set_index('name')
    g = lambda n: (
        d.loc[n].roc,
        d.loc[n].roc_lo,
        d.loc[n].roc_hi,
        d.loc[n].pr,
        d.loc[n].pr_lo,
        d.loc[n].pr_hi,
    )
    o = [
        ('Emi-Johnson & Nkrumah 2025', 0.667, None),
        ('Moghadam & Jabin 2026 †', 0.659, 0.213),
        ('Salim & Ibrahim 2026', 0.664, 0.215),
        ('Ours, T3 †', *g('all enc, T3, grouped')),
        ('Ours, T3 + memory †', *g('all enc, T3+memory, grouped')),
    ]
    f, ax = plt.subplots(1, 2, figsize=(7.16, 1.7), sharey=True, gridspec_kw={'wspace': 0.08})
    for i, r in enumerate(o[::-1]):
        for a, j in ((ax[0], 0), (ax[1], 1)):
            if len(r) > 3:
                m, lo, hi = r[1 + 3 * j : 4 + 3 * j]
                a.plot([lo, hi], [i, i], color=B, lw=1.6)
                a.plot(m, i, 'o', color=B, ms=5)
            else:
                m = r[1 + j]
                if m is None:
                    a.text(0.2115, i, 'PR-AUC not reported', va='center', fontsize=7, color='#666')
                    continue
                a.plot(m, i, 's', color=G, ms=5)
            a.annotate(f'{m:.3f}', (m, i), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=7)
    ax[0].set_yticks(range(5), [r[0] for r in o[::-1]])
    ax[0].set_xlabel('ROC-AUC')
    ax[1].set_xlabel('PR-AUC')
    [a.grid(axis='x') for a in ax]
    ax[0].set_ylim(-0.5, 4.7)
    ax[0].set_xlim(0.654, 0.6975)
    ax[1].set_xlim(0.209, 0.259)
    save(f, 'bench')


def fig_stages():
    P = pd.read_csv(OUT + '/f_policy.csv')
    S = json.load(open(OUT + '/e_strat.json'))
    f, a = plt.subplots(figsize=(3.45, 1.9))
    cap = [(c, al) for c in (10, 20, 30) for al in (0.02, 0.05)]
    for i, (c, al) in enumerate(cap[::-1]):
        r = [x for x in S if x['cap'] == c and x['alpha'] == al][0]
        l = 0
        for v, co in ((r['s0'], B), (r['s2'], O), (1 - r['early'], '#d5d5d5')):
            a.barh(i, v * 100, left=l, color=co, height=0.62, edgecolor='white', lw=1.2)
            a.text(l + v * 50, i, f'{v*100:.0f}', ha='center', va='center', fontsize=7, color=INK)
            l += v * 100
    a.set_yticks(range(6), [f'{c}% cap, α = {int(al*100)}%' for c, al in cap[::-1]])
    a.set_xlim(0, 100)
    a.set_xlabel('Share of patients (%)')
    a.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in (B, O, '#d5d5d5')],
        ['At registration (T0)', 'During stay (T2)', 'At discharge (T3)'],
        ncol=3,
        loc='upper center',
        bbox_to_anchor=(0.38, 1.2),
        fontsize=6.5,
        handlelength=1,
        columnspacing=0.9,
    )
    save(f, 'stages')


def fig_calib():
    C = json.load(open(T6 + 'phase2_smoothed_cal_curves.json'))
    d = pd.read_csv(T7 + 'v7_calibration_debiased_CIs.csv').set_index('Model')
    f, ax = plt.subplots(1, 2, figsize=(7.16, 2.3), gridspec_kw={'wspace': 0.55})
    a = ax[0]
    for k, c, l in (
        ('T3 LightGBM (OOF-Platt)', B, 'No resampling + Platt'),
        ('T3 LightGBM (InFold_SMOTE)', O, 'SMOTE, raw'),
        ('T3 LR (OHE, Calibrated)', A_, 'Logistic regression'),
    ):
        x = np.array(C[k]['pred'])
        y = np.array(C[k]['obs_smooth'])
        s = 100 if max(x) <= 1 else 1
        m = x * s <= 35
        a.plot(x[m] * s, y[m] * s, color=c, label=l)
    a.plot([0, 35], [0, 35], color=INK, lw=0.8, ls=(0, (4, 2)))
    a.set_xlim(0, 35)
    a.set_ylim(0, 35)
    a.set_xlabel('Predicted risk (%)')
    a.set_ylabel('Observed rate (%)')
    a.legend(loc='upper left')
    a.grid()
    a.set_title('(a) Smoothed calibration at discharge')
    a = ax[1]
    o = [
        'T0 LightGBM (OOF-Platt)',
        'T2 LightGBM (OOF-Platt)',
        'T3 LightGBM (Raw)',
        'T3 LightGBM (OOF-Platt)',
        'T3 LR (Nom-OHE, Calib.)',
        'T3 LightGBM (InFold SMOTE Raw)',
        'T3 LightGBM (InFold SMOTE+Platt)',
    ]
    n = ['T0', 'T2', 'T3, raw', 'T3, Platt', 'T3, logistic', 'T3, SMOTE raw', 'T3, SMOTE + Platt']
    for i, (k, l) in enumerate(list(zip(o, n))[::-1]):
        m, lo, hi = ci(d.loc[k, 'Slope_95CI'])
        a.plot([lo, hi], [i, i], color=B)
        a.plot(m, i, 'o', color=B, ms=5)
        a.text(1.27, i, f'{m:.2f}', va='center', fontsize=7)
    a.set_yticks(range(7), n[::-1])
    a.axvline(1, color=INK, lw=0.8, ls=(0, (4, 2)))
    a.set_xlim(0.5, 1.35)
    a.set_xlabel('Calibration slope (95% CI; ideal = 1)')
    a.set_title('(b) Calibration slope')
    a.grid(axis='x')
    save(f, 'calib')


def fig_shift():
    d = pd.read_csv(T6 + 'phase3_idorder_and_shift_validation.csv')
    o = [
        ('ID-Ordered 80/20 (Earliest->Latest)', 'Latest 20% by ID'),
        ('LOSGO Held-Out: InternalMedicine', 'Internal medicine'),
        ('LOSGO Held-Out: Emergency/Trauma', 'Emergency/trauma'),
        ('LOSGO Held-Out: Family/GeneralPractice', 'Family/general practice'),
        ('LOSGO Held-Out: Cardiology', 'Cardiology'),
        ('LOSGO Held-Out: Surgery-General', 'General surgery'),
    ]
    f, a = plt.subplots(figsize=(3.45, 2.3))
    for i, (k, l) in enumerate(o[::-1]):
        for m, c, mk, dy in (
            ('T3 LightGBM (OOF-Platt)', B, 'o', 0.14),
            ('T0 LightGBM (OOF-Platt)', O, 's', -0.14),
        ):
            r = d[(d.Validation_Design == k) & (d.Model == m)].iloc[0]
            lo, hi = ci(r.ROC_CI)
            a.plot([lo, hi], [i + dy] * 2, color=c)
            a.plot(
                r.ROC_AUC,
                i + dy,
                mk,
                color=c,
                ms=4.5,
                label=('T3 discharge' if mk == 'o' else 'T0 registration') if i == 0 else None,
            )
    a.set_yticks(range(6), [x[1] for x in o[::-1]])
    a.set_xlabel('ROC-AUC on the held-out group (95% CI)')
    a.grid(axis='x')
    a.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.4, 1.14))
    save(f, 'shift')


for k, v in list(globals().items()):
    if k.startswith('fig_') and (not which or k[4:] in which):
        v()
