# Staged Commit-or-Defer Framework for Early 30-Day Readmission Triage in Type 2 Diabetes

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, results and figures for:

> W. A. Feleke, Y. D. Haile, T. Bloch, H. Mazumdar, and S. K. Singh, "A Staged Commit-or-Defer Framework for Early 30-Day Readmission Triage in Type 2 Diabetes," manuscript prepared for *IEEE Access*, 2027.

Models that predict readmission are most accurate at discharge, when little time is left to act. This framework decides, for each patient, whether to alert early, clear early, or wait for discharge information.

- **Forward projection.** During the stay, the framework forecasts where the patient will be discharged and averages the discharge-time risk over those destinations.
- **Bounded cost.** Conformal risk control limits the recall lost by clearing patients early, and also limits extra alerts.
- **Group-wise calibration.** The limits can be set within age or race groups.
- **Patient memory.** Earlier stays of the same patient are carried into the patient state.

![Behavior of the commit-or-defer rule](commit_or_defer/figures/policy.png)

## Main results

Means over 20 repeated splits of 69,970 index admissions, with follow-up capacity for 30% of patients:

| Policy | Limit on lost recall | Decided before discharge | Recall | Alert volume |
|---|:---:|:---:|:---:|:---:|
| Wait for discharge | - | 0% | 48.8% | 29.8% |
| Same-stage risk | 5% | 53.5% | 47.5% | 30.4% |
| **Forward projection** | 5% | **58.8%** | 47.3% | 30.3% |
| Same-stage risk | 2% | 41.0% | 50.0% | 31.7% |
| **Forward projection** | 2% | **45.1%** | 49.8% | 31.8% |

The limit holds on average. At 5%, the recall lost with forward projection was above the limit in 3 of the 20 splits.

Further checks (`k_summary.txt` in `commit_or_defer/results/`):

- The gain of projection comes from the destination forecast for the individual patient. With the same destination mix for everyone, 49.3% are decided early.
- Without the fields that are totals for the whole stay, 51.6% are decided early with projection and 47.1% with the same-stage risk.
- On second stays, and on first stays cut to the same 16,344 patients, the gain of projection is about 3 points and not significant.

The results are retrospective and have not been validated on a second dataset. This code is for research and not for clinical use.

## Run it

1. Download *Diabetes 130-US Hospitals for Years 1999-2008* from the UCI Machine Learning Repository ([10.24432/C5230J](https://doi.org/10.24432/C5230J)) and place `diabetic_data.csv` (101,766 rows) in this folder.
2. Install the packages: `pip install -r requirements.txt`
3. Run every experiment, which takes about 40 minutes on 4 cores:

   ```bash
   JOBS=2 bash commit_or_defer/run_all.sh
   ```

[`commit_or_defer/README.md`](commit_or_defer/README.md) lists which script produces which table and figure.

## Contents

| Folder | Holds |
|---|---|
| `commit_or_defer/` | The method, the experiments, their results and the figures |
| `notebooks/` | Notebook for the information ladder, calibration, resampling, fairness and simulator analyses |
| `tables_v6/`, `tables_v7/`, `tables_v8/` | Saved tables of those analyses |

The LACE baseline of the paper comes from `commit_or_defer/08_lace_baseline.py` (ROC-AUC 0.549). It replaces the value in `tables_v8/` (0.545), whose code was not published. UCI stores most diagnosis codes without decimals, so some of its comorbidity rules cannot match. `11_lace_code_check.py` matches whole-number codes instead, which gives 0.549 to 0.554.

## Origin

The notebook, the saved tables, and `ladder_prep.py` and `ladder_metrics.py` come from [er-wasihunageru/diabetes-readmission-tier-ladder-dt](https://github.com/er-wasihunageru/diabetes-readmission-tier-ladder-dt), release v1.0.2 ([10.5281/zenodo.24826929](https://doi.org/10.5281/zenodo.24826929)), by Wasihun Ageru Feleke, Yeabsira Dereje Haile and Tarannum Bloch, under the MIT License. The commit-or-defer method and its experiments are new here. An AI system (Claude, Anthropic) was used to propose the method and to write its code and figures.

## Citation

Please cite the paper named above. `CITATION.cff` holds the details. The code is released under the [MIT License](LICENSE).
