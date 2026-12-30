# ==============================================================================
# PHASE 1 (v6) — COHORT 17-PATIENT AUDIT, FIXED CLINICAL SCORES (TRAIN-CV),
#                4-TIER INFORMATION-AVAILABILITY LADDER (T0 -> T3) WITH
#                INDEPENDENT SELECTION, LACE/DISPOSITION BASELINES, &
#                DUAL-FAMILY RESAMPLING SCREENING (LR + LightGBM)
# Closes Reviewer Items: M1, M2, D, Part 3 (#2, #8)
# ==============================================================================
import warnings, re, time, json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import optuna

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42
rng = np.random.RandomState(SEED)

# ------------------------------------------------------------------------------
# 0. Auto-locate project directory & dataset (Windows local / Colab safe)
# ------------------------------------------------------------------------------
_candidates = [
    Path.cwd(),
    Path.cwd() / "Digital-Twin-Diabetes",
    Path(str(Path.cwd().parent)),
    Path("/content/drive/MyDrive/Digital-Twin-Diabetes"),
]
PROJECT_DIR, DATA_PATH = None, None
for _p in _candidates:
    for _fn in ("diabetic_data.csv", "diabetic_data (1).csv"):
        if (_p / _fn).exists():
            PROJECT_DIR, DATA_PATH = _p, _p / _fn
            break
    if DATA_PATH is not None:
        break
assert DATA_PATH is not None, "Could not locate diabetic_data.csv!"

TABLE_V6 = PROJECT_DIR / "tables_v6"
TABLE_V6.mkdir(parents=True, exist_ok=True)
print(f"✓ Dataset   : {DATA_PATH}")
print(f"✓ Output dir: {TABLE_V6}")

df_raw = pd.read_csv(DATA_PATH).replace("?", np.nan)
DEAD_HOSPICE = {11, 13, 14, 19, 20, 21}

# ==============================================================================
# PART 1.1 — 17-PATIENT COHORT ARITHMETIC AUDIT (Part 3 #8)
# ==============================================================================
print("\n" + "="*88)
print("  PART 1.1 — COHORT ARITHMETIC AUDIT (EXCLUDE-THEN-DEDUP vs DEDUP-THEN-EXCLUDE)")
print("="*88)
df_g = df_raw[df_raw["gender"].isin(["Male", "Female"])].sort_values("encounter_id").copy()
n_pts_valid_gender = df_g["patient_nbr"].nunique()

# Order A (v5): Exclude deceased/hospice first, then keep first encounter
df_orderA = df_g[~df_g["discharge_disposition_id"].isin(DEAD_HOSPICE)].drop_duplicates("patient_nbr", keep="first").reset_index(drop=True)

# Order B (strict index): Keep first chronological encounter first, then exclude if index encounter ended in death/hospice
df_first_all = df_g.drop_duplicates("patient_nbr", keep="first").reset_index(drop=True)
dh_first_mask = df_first_all["discharge_disposition_id"].isin(DEAD_HOSPICE)
df_orderB = df_first_all[~dh_first_mask].reset_index(drop=True)

extra_pts = set(df_orderA["patient_nbr"]) - set(df_orderB["patient_nbr"])
print(f"Valid-gender unique patients      : {n_pts_valid_gender:,}")
print(f"Order A (Exclude -> Dedup, v5)    : {len(df_orderA):,} (readm <30d = {(df_orderA['readmitted']=='<30').mean()*100:.2f}%)")
print(f"Order B (Dedup -> Exclude, strict): {len(df_orderB):,} (excluded {dh_first_mask.sum():,} index DH; readm <30d = {(df_orderB['readmitted']=='<30').mean()*100:.2f}%)")
print(f"Difference (Order A - Order B)    : {len(extra_pts)} patients")

extra_first_visits = df_first_all[df_first_all["patient_nbr"].isin(extra_pts)]
print("\nBreakdown of those 17 patients' TRUE FIRST encounter discharge_disposition_id:")
print(extra_first_visits["discharge_disposition_id"].value_counts().to_frame("count").to_string())
print("  (UCI IDs: 11=Expired, 13=Hospice/home, 14=Hospice/medical facility, 19-21=Expired variants)")

# Adopt STRICT Order B (Dedup -> Exclude, N=69,970) OR verify both?
# Using strict Order B ensures EVERY retained row is genuinely the patient's true chronological first encounter!
df = df_orderB.copy()
df["target"] = (df["readmitted"] == "<30").astype(int)
df = df.drop(columns=[c for c in ["weight", "payer_code", "readmitted"] if c in df.columns])
for c in ["A1Cresult", "max_glu_serum"]:
    df[c] = df[c].fillna("NotTested")
df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")

print(f"\n✓ Adopted strict index-encounter cohort (Order B): N = {len(df):,} unique patients "
      f"({df['target'].sum():,} events, {df['target'].mean()*100:.2f}% prevalence)")

# ==============================================================================
# PART 1.2 — FIXED FEATURE ENGINEERING + LACE INDEX (D, M1)
# ==============================================================================
def _icd9_grp(code):
    s = str(code).strip()
    if s in ("nan", "None", "?", ""): return "Missing"
    if s.startswith("V"): return "Supplementary_V"
    if s.startswith("E"): return "External_Injury"
    try: v = float(s)
    except ValueError: return "Other"
    if 250 <= v < 251: return "Diabetes"
    if 1 <= v <= 139: return "Infectious"
    if 140 <= v <= 239: return "Neoplasms"
    if 240 <= v <= 279: return "Endocrine"
    if 280 <= v <= 289: return "Blood"
    if 290 <= v <= 319: return "Mental"
    if 320 <= v <= 389: return "Nervous"
    if 390 <= v <= 459: return "Circulatory"
    if 460 <= v <= 519: return "Respiratory"
    if 520 <= v <= 579: return "Digestive"
    if 580 <= v <= 629: return "Genitourinary"
    if 630 <= v <= 679: return "Pregnancy"
    if 680 <= v <= 709: return "Skin"
    if 710 <= v <= 739: return "Musculoskeletal"
    if 740 <= v <= 759: return "Congenital"
    if 760 <= v <= 799: return "Symptoms_Illdefined"
    if 800 <= v <= 999: return "Injury_Poisoning"
    return "Other"

for c in ["diag_1", "diag_2", "diag_3"]:
    df[c + "_grp"] = df[c].apply(_icd9_grp)

CW = {"Circulatory":1, "Respiratory":1, "Digestive":1, "Genitourinary":1,
      "Diabetes":1, "Nervous":1, "Neoplasms":2, "Injury_Poisoning":1, "Mental":1}
df["charlson"] = [sum(CW.get(g, 0) for g in {a, b, c})
                  for a, b, c in zip(df["diag_1_grp"], df["diag_2_grp"], df["diag_3_grp"])]

# --- T0 (Strict Registration / Admission) features ---
age_map = {f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)}
df["age_numeric"]   = df["age"].map(age_map).astype(float)
df["age_group"]     = pd.cut(df["age_numeric"], bins=[-1, 29, 54, 69, 100],
                             labels=["Young", "Middle", "OlderAdult", "Senior70Plus"])
df["age_70plus"]    = (df["age_numeric"] >= 70).astype(int)  # Fixed: [70-100) exact brackets
df["total_visits"]  = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
df["high_utiliser"] = (df["number_inpatient"] > 2).astype(int)
df["er_ratio"]      = df["number_emergency"] / (df["total_visits"] + 1.0)

# --- T1 (+ Baseline Lab Testing & Documented Hyperglycemia — FIXED coding!) ---
df["a1c_tested"]      = (df["A1Cresult"] != "NotTested").astype(int)
df["glu_tested"]      = (df["max_glu_serum"] != "NotTested").astype(int)
df["any_glyc_tested"] = ((df["a1c_tested"] == 1) | (df["glu_tested"] == 1)).astype(int)
# Elevation above normal (0 = NotTested or Normal; 1 = Moderate >7/>200; 2 = High >8/>300)
df["a1c_elev_level"]  = df["A1Cresult"].map({"NotTested":0, "Norm":0, ">7":1, ">8":2}).fillna(0).astype(int)
df["glu_elev_level"]  = df["max_glu_serum"].map({"NotTested":0, "Norm":0, ">200":1, ">300":2}).fillna(0).astype(int)
df["glyc_elev_score"] = df["a1c_elev_level"] + df["glu_elev_level"]  # 0..4 documented hyperglycemia
df["hba1c_high"]      = (df["a1c_elev_level"] >= 1).astype(int)
df["poor_glycemic"]   = ((df["a1c_elev_level"] >= 1) | (df["glu_elev_level"] >= 1)).astype(int)

# --- T2 (+ In-Stay Clinical Course: Diagnoses & Medications Administered/Titrated) ---
DMEDS = [m for m in [
    "metformin","repaglinide","nateglinide","chlorpropamide","glimepiride",
    "acetohexamide","glipizide","glyburide","tolbutamide","pioglitazone",
    "rosiglitazone","acarbose","miglitol","troglitazone","tolazamide",
    "examide","citoglipton","insulin","glyburide-metformin",
    "glipizide-metformin","glimepiride-pioglitazone",
    "metformin-rosiglitazone","metformin-pioglitazone"
] if m in df.columns]
md = df[DMEDS]
df["med_count"]           = (md != "No").sum(axis=1)
df["med_changes"]         = md.isin(["Up", "Down"]).sum(axis=1)
df["med_intensified"]     = (md == "Up").sum(axis=1)
df["med_reduced"]         = (md == "Down").sum(axis=1)
df["on_insulin"]          = (df["insulin"] != "No").astype(int)
df["polypharmacy"]        = (df["num_medications"] >= 15).astype(int)
df["distinct_dx_systems"] = [len({a, b, c}) for a, b, c in zip(df["diag_1_grp"], df["diag_2_grp"], df["diag_3_grp"])]
dxm = df[["diag_1_grp", "diag_2_grp", "diag_3_grp"]]
df["has_circulatory"]     = dxm.eq("Circulatory").any(axis=1).astype(int)
df["has_diabetes_dx"]     = dxm.eq("Diabetes").any(axis=1).astype(int)
df["has_respiratory"]     = dxm.eq("Respiratory").any(axis=1).astype(int)
df["insulin_x_a1c"]       = df["on_insulin"] * df["hba1c_high"]
df["insulin_change"]      = df["med_intensified"] * df["on_insulin"]
df["burden_severity"]     = df["total_visits"] * df["charlson"]
df["risk_score"]          = (df["age_numeric"]/10.0 + df["number_inpatient"]*2.0
                             + df["num_medications"]/5.0 + df["charlson"]*0.5)

# --- T3 (+ Discharge-Finalized & Stay-Duration Variables) ---
df["procedure_density"] = df["num_procedures"]     / (df["time_in_hospital"] + 1.0)
df["lab_burden"]        = df["num_lab_procedures"] / (df["time_in_hospital"] + 1.0)
df["los_x_meds"]        = df["time_in_hospital"]   * df["num_medications"]

# --- Standard LACE Index Baseline (van Walraven et al., CMAJ 2010; range 1-19) ---
# L: LOS (1=1, 2=2, 3=3, 4-6=4, 7-13=5, >=14=7)
L_pts = np.select(
    [df["time_in_hospital"] <= 1, df["time_in_hospital"] == 2, df["time_in_hospital"] == 3,
     df["time_in_hospital"].between(4, 6), df["time_in_hospital"].between(7, 13)],
    [1, 2, 3, 4, 5], default=7
)
# A: Acuity (Emergency admission_type_id == 1 -> 3 pts)
A_pts = (df["admission_type_id"] == 1).astype(int) * 3
# C: Comorbidity (Charlson 0->0, 1->1, 2->2, 3->3, >=4->5)
C_pts = np.where(df["charlson"] >= 4, 5, df["charlson"])
# E: ED visits (0->0, 1->1, 2->2, 3->3, >=4->4; UCI 12-month proxy)
E_pts = np.minimum(df["number_emergency"], 4)
df["LACE_score"] = (L_pts + A_pts + C_pts + E_pts).astype(int)

# Stratified 80/20 Train/Test Split (SEED=42)
y = df["target"].reset_index(drop=True)
X_raw_full = df.drop(columns=["target", "encounter_id", "patient_nbr", "diag_1", "diag_2", "diag_3", "age"] + DMEDS).reset_index(drop=True)

tr_idx, te_idx = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)
X_tr_raw, X_te_raw = X_raw_full.iloc[tr_idx].copy(), X_raw_full.iloc[te_idx].copy()
y_tr, y_te         = y.iloc[tr_idx].copy(), y.iloc[te_idx].copy()

# Leakage-safe mode imputation & encoding strictly fit on X_tr_raw
non_num_cols = [c for c in X_tr_raw.columns if not pd.api.types.is_numeric_dtype(X_tr_raw[c])]
for c in non_num_cols:
    if X_tr_raw[c].isnull().any() or X_te_raw[c].isnull().any():
        mv = X_tr_raw[c].mode()[0]
        X_tr_raw[c] = X_tr_raw[c].fillna(mv)
        X_te_raw[c] = X_te_raw[c].fillna(mv)

# Preserve LACE separately (external clinical baseline, not fed as an extra ML feature)
lace_tr = X_tr_raw.pop("LACE_score").values
lace_te = X_te_raw.pop("LACE_score").values
disp_tr_raw = X_tr_raw["discharge_disposition_id"].values.copy()
disp_te_raw = X_te_raw["discharge_disposition_id"].values.copy()

# Encode: ordinal/binary + training frequency + one-hot
for col, m in {
    "age_group":   {"Young":0, "Middle":1, "OlderAdult":2, "Senior70Plus":3},
    "gender":      {"Male":0, "Female":1},
    "change":      {"No":0, "Ch":1},
    "diabetesMed": {"No":0, "Yes":1},
}.items():
    X_tr_raw[col] = X_tr_raw[col].astype(str).map(m).fillna(0).astype(int)
    X_te_raw[col] = X_te_raw[col].astype(str).map(m).fillna(0).astype(int)

spec_freq = X_tr_raw["medical_specialty"].value_counts(normalize=True)
X_tr_raw["medical_specialty_freq"] = X_tr_raw["medical_specialty"].map(spec_freq).fillna(0)
X_te_raw["medical_specialty_freq"] = X_te_raw["medical_specialty"].map(spec_freq).fillna(0)
X_tr_raw = X_tr_raw.drop(columns=["medical_specialty"])
X_te_raw = X_te_raw.drop(columns=["medical_specialty"])

# Drop raw string A1Cresult / max_glu_serum (replaced by clean split tested + elevation indicators!)
X_tr_raw = X_tr_raw.drop(columns=["A1Cresult", "max_glu_serum"])
X_te_raw = X_te_raw.drop(columns=["A1Cresult", "max_glu_serum"])

ohe_cols = [c for c in X_tr_raw.columns if not pd.api.types.is_numeric_dtype(X_tr_raw[c])]
X_tr = pd.get_dummies(X_tr_raw, columns=ohe_cols, drop_first=True, dtype=int)
X_te = pd.get_dummies(X_te_raw, columns=ohe_cols, drop_first=True, dtype=int).reindex(columns=X_tr.columns, fill_value=0)

def _clean_col(s):
    s = re.sub(r"[^\w]+", "_", str(s), flags=re.ASCII).strip("_")
    return ("f_" + s) if s[0].isdigit() else s

cmap = {c: _clean_col(c) for c in X_tr.columns}
X_tr = X_tr.rename(columns=cmap)
X_te = X_te.rename(columns=cmap)

# Define Exact 4-Tier Information-Availability Column Lists (strictly nested T0 < T1 < T2 < T3)
RACE_COLS = [c for c in X_tr.columns if c.startswith("race_")]
DIAG_OHE  = [c for c in X_tr.columns if c.startswith(("diag_1_grp_", "diag_2_grp_", "diag_3_grp_"))]

T0_COLS = [
    "gender", "age_numeric", "age_group", "age_70plus",
    "admission_type_id", "admission_source_id", "medical_specialty_freq",
    "number_outpatient", "number_emergency", "number_inpatient",
    "total_visits", "high_utiliser", "er_ratio"
] + RACE_COLS

T1_ADD = [
    "a1c_tested", "glu_tested", "any_glyc_tested",
    "a1c_elev_level", "glu_elev_level", "glyc_elev_score",
    "hba1c_high", "poor_glycemic"
]
T1_COLS = T0_COLS + T1_ADD

T2_ADD = [
    "num_medications", "number_diagnoses", "change", "diabetesMed",
    "med_count", "med_changes", "med_intensified", "med_reduced",
    "on_insulin", "polypharmacy", "charlson", "distinct_dx_systems",
    "has_circulatory", "has_diabetes_dx", "has_respiratory",
    "insulin_x_a1c", "insulin_change", "burden_severity", "risk_score"
] + DIAG_OHE
T2_COLS = T1_COLS + T2_ADD

T3_ADD = [
    "discharge_disposition_id", "time_in_hospital", "num_procedures",
    "num_lab_procedures", "procedure_density", "lab_burden", "los_x_meds"
]
T3_COLS = T2_COLS + T3_ADD

assert set(T3_COLS) == set(X_tr.columns), f"Unassigned cols: {set(X_tr.columns) ^ set(T3_COLS)}"
print(f"✓ 4-Tier Ladder column counts -> T0: {len(T0_COLS)} | T1: {len(T1_COLS)} | T2: {len(T2_COLS)} | T3: {len(T3_COLS)}")

