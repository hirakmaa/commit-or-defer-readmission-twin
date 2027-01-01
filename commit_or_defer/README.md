# Commit-or-defer experiments

Run everything from the repository root, which must hold `diabetic_data.csv` (101,766 rows, from the UCI Machine Learning Repository):

```bash
JOBS=2 bash commit_or_defer/run_all.sh
```

| Script | Produces |
|---|---|
| `01_reproduce_ladder.py` | Four-stage LightGBM ladder (Table 4) |
| `02_fit_twin.py strat\|shift\|seedN` | Stage risks, destination forecast and forward projection. `FAM=lr` uses logistic regression |
| `03_policies_and_validity.py strat 300\|shift` | Policies, unguarded rules, and the check of Proposition 1 (Fig. 6b) |
| `04_benchmark_and_memory.py` | Patient-grouped benchmark and patient memory (Fig. 9, Table 8) |
| `05_bootstrap_intervals.py strat\|shift\|strat_lr` | Primary-split results with bootstrap intervals (Fig. 7) |
| `06_repeated_splits.py` | 20 repeated splits and corrected t tests (Table 5, Fig. 6a) |
| `07_groupwise_calibration.py` | Pooled against group-wise calibration (Fig. 6c) |
| `08_lace_baseline.py` | LACE rows of Tables 4 and 9 |
| `10_matched_alerts.py` | Remaining rows of Table 9 |
| `11_lace_code_check.py` | LACE range in the Limitations (whole-number diagnosis codes) |
| `12_additional_checks.py seedN [second\|small]` | Ablation of the projection, stricter stages, destination coding, later stays, and the accuracy-gap method of Ringel et al. (our implementation) |
| `13_additional_summary.py` | Tables 6 and 7 and their p values, from the runs of script 12 |
| `09_figures.py` | Figures 1 to 9 |

`twin_rule.py` holds the method: threshold calibration (Algorithm 1) and the triage rule (Algorithm 2).
`ladder_prep.py` and `ladder_metrics.py` hold the cohort, feature and metric code of the notebook, unchanged.
`common.py` holds shared settings. Figures 4, 5 and 8 also read the saved tables in `tables_v6/` and `tables_v7/`.

`results/` holds the summary outputs used in the paper. The fitted risks of each split (`b_*`) are rebuilt by `02_fit_twin.py`, and the per-seed files `k_auc_*` and `k_pol_*` by `12_additional_checks.py`. `k_summary.txt` is the printed summary of script 13. The results were made with Python 3 and numpy 2.5.3, pandas 3.0.5,
scipy 1.18.1, scikit-learn 1.10.0 and lightgbm 4.7.0, which differ slightly from `requirements.txt`.

LACE: `08_lace_baseline.py` uses the published LACE weights and gives ROC-AUC 0.5494. With the original Charlson
weights the same script reproduces the notebook's value of 0.5523.
