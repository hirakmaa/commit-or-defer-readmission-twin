#!/usr/bin/env bash
# Runs every experiment of the paper. Start it from the repository root, which must hold diabetic_data.csv.
# JOBS sets how many of the repeated splits are fitted at the same time.
set -euo pipefail
D=commit_or_defer
JOBS=${JOBS:-2}
python $D/01_reproduce_ladder.py
python $D/02_fit_twin.py strat
python $D/02_fit_twin.py shift
FAM=lr python $D/02_fit_twin.py strat
seq 1 20 | xargs -P "$JOBS" -I{} python $D/02_fit_twin.py seed{}
python $D/03_policies_and_validity.py strat 300
python $D/03_policies_and_validity.py shift
python $D/04_benchmark_and_memory.py
python $D/05_bootstrap_intervals.py strat
python $D/05_bootstrap_intervals.py shift
python $D/05_bootstrap_intervals.py strat_lr
python $D/06_repeated_splits.py
python $D/07_groupwise_calibration.py
python $D/08_lace_baseline.py
python $D/10_matched_alerts.py
python $D/11_lace_code_check.py
python $D/09_figures.py projection policy ladder calib bench stages shift
