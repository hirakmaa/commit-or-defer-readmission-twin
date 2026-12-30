import json, re, os, sys, warnings

warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lightgbm import LGBMClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get('REPO', os.path.dirname(HERE))
OUT = os.environ.get('OUT', os.path.join(HERE, 'results'))
os.makedirs(OUT, exist_ok=True)


def prep(quiet=True):
    """run the notebook's cohort + feature code (notebook cell 185) unchanged; cwd must hold diabetic_data.csv"""
    import io, contextlib

    ns = {'__name__': 'prep'}
    with contextlib.redirect_stdout(io.StringIO() if quiet else sys.stdout):
        exec(compile(open(HERE + '/ladder_prep.py').read(), 'prep', 'exec'), ns)
    return ns


BP = json.load(open(REPO + '/tables_v6/phase1_tier_configs.json'))['best_params']
BP = {k[:2]: v for k, v in BP.items()}


def lgbm(t, nj=1, **kw):
    return LGBMClassifier(**{**BP[t], 'n_jobs': nj, **kw})


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Platt:
    """estimator with 5-fold out-of-fold Platt scaling"""

    def __init__(s, build, seed=42):
        s.build = build
        s.seed = seed

    def fit(s, X, y):
        y = np.asarray(y)
        o = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s.seed).split(X, y):
            o[b] = s.build().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
        s.lr = LogisticRegression(C=1e9, max_iter=1000).fit(logit(o)[:, None], y)
        s.oof = s.lr.predict_proba(logit(o)[:, None])[:, 1]
        s.m = s.build().fit(X, y)
        return s

    def p(s, X):
        return s.lr.predict_proba(logit(s.m.predict_proba(X)[:, 1])[:, None])[:, 1]
