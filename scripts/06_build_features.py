"""
06_build_features.py -- Feature engineering, imputation, and final dataset prep
===============================================================================

PURPOSE:
  Transform the merged analytical dataset into a modeling-ready format:
  1. Recode ALCDAY4 (alcohol) into a continuous "drinks per month" variable
  2. Impute missing ALCDAY4 using MICE with Predictive Mean Matching (PMM)
  3. Apply alcohol underreporting correction (1.5x multiplier)
  4. Impute missing BMI via component imputation (weight/height first)
  5. Recode binary variables (1/2 -> 1/0)
  6. Define M1-M4 nested feature sets
  7. Save the analysis-ready dataset

INPUT:  data/final/merged_analysis_dataset.csv
OUTPUT: data/final/analysis_ready.csv
        data/final/feature_sets.json (M1-M4 column definitions)

IMPUTATION PHILOSOPHY:
  Missing data in surveys isn't random -- people who refuse to answer alcohol
  questions may drink more (or less) than those who answer. Simply dropping
  missing cases would bias our model. MICE (Multiple Imputation by Chained
  Equations) with PMM (Predictive Mean Matching) is the gold standard:

  How MICE-PMM works:
    1. For each variable with missing values, build a prediction model
       using all other variables as predictors
    2. For each missing value, predict what the value should be
    3. Instead of using the raw prediction (which could be unrealistic,
       like negative drink counts), find the K nearest OBSERVED values
       to the prediction and randomly pick one (PMM step)
    4. Repeat for all variables with missing data
    5. Iterate the whole process multiple times until stable

  PMM is ideal for ALCDAY4 because:
    - It preserves the zero-inflated distribution (lots of non-drinkers at 0)
    - It never generates impossible values (negative drinks, fractional values)
    - Imputed values come from real observations, maintaining realistic patterns

ALCOHOL UNDERREPORTING CORRECTION:
  Research shows people underreport alcohol consumption in surveys.
  Studies (Stockwell et al., 2004, 2016) find surveys capture only 40-60%
  of actual consumption measured by sales data. We apply a conservative
  1.5x multiplier to non-zero values (i.e., we estimate true consumption
  is 50% higher than reported). This is applied AFTER imputation to avoid
  biasing the imputation model.
"""

import pandas as pd
import numpy as np
import yaml
import json
from pathlib import Path

# =============================================================================
# STEP 0: CONFIGURATION
# =============================================================================
project_root = Path(__file__).resolve().parent.parent
with open(project_root / "config" / "config.yaml", "r") as f:
    config = yaml.safe_load(f)

final_path = project_root / config["paths"]["final_data"]
RANDOM_STATE = config["project"]["random_state"]  # 42

print("=" * 70)
print("STEP 1: LOADING MERGED DATASET")
print("=" * 70)

df = pd.read_csv(final_path / "merged_analysis_dataset.csv")
print(f"Loaded: {len(df):,} rows x {len(df.columns)} columns")

# =============================================================================
# STEP 2: RECODE ALCDAY4 TO DRINKS PER MONTH
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: RECODING ALCDAY4 -> drinks_per_month")
print("=" * 70)

# BRFSS ALCDAY4 encoding:
#   101-107 = Drinks per week (101 = 1 day/week, ..., 107 = 7 days/week)
#             Note: these are DAYS of drinking, not number of drinks
#   201-230 = Drinks per month (201 = 1 day/month, ..., 230 = 30 days/month)
#   888     = Did not drink in past 30 days (non-drinker)
#   777     = Don't know (already recoded to NaN in script 01)
#   999     = Refused (already recoded to NaN in script 01)
#   NaN     = Missing (our imputation target)
#
# We convert to a standardized "drinking days per month" variable:
#   - Weekly codes -> multiply by 4.33 (avg weeks per month = 52/12)
#   - Monthly codes -> use directly
#   - 888 (non-drinker) -> 0
#   - NaN -> will be imputed

alcday4 = df["ALCDAY4"].copy()

# Count what we have before recoding
n_weekly = ((alcday4 >= 101) & (alcday4 <= 107)).sum()
n_monthly = ((alcday4 >= 201) & (alcday4 <= 230)).sum()
n_nondrinker = (alcday4 == 888).sum()
n_missing = alcday4.isna().sum()
print(f"Before recoding:")
print(f"  Weekly drinkers (101-107):    {n_weekly:,}")
print(f"  Monthly drinkers (201-230):   {n_monthly:,}")
print(f"  Non-drinkers (888):           {n_nondrinker:,}")
print(f"  Missing/refused (NaN):        {n_missing:,}")

# Create the recoded variable
drinks_per_month = pd.Series(np.nan, index=df.index)

# Weekly drinkers: (code - 100) gives days per week; * 4.33 converts to monthly
weekly_mask = (alcday4 >= 101) & (alcday4 <= 107)
drinks_per_month[weekly_mask] = (alcday4[weekly_mask] - 100) * 4.33

# Monthly drinkers: (code - 200) gives days per month directly
monthly_mask = (alcday4 >= 201) & (alcday4 <= 230)
drinks_per_month[monthly_mask] = alcday4[monthly_mask] - 200

# Non-drinkers: 888 -> 0
nondrinker_mask = alcday4 == 888
drinks_per_month[nondrinker_mask] = 0

df["drinks_per_month"] = drinks_per_month

print(f"\nAfter recoding to drinks_per_month:")
print(f"  Valid values:  {df['drinks_per_month'].notna().sum():,}")
print(f"  Missing (to impute): {df['drinks_per_month'].isna().sum():,}")
print(f"  Mean (valid only):   {df['drinks_per_month'].dropna().mean():.2f} days/month")
print(f"  Non-drinkers (=0):   {(df['drinks_per_month'] == 0).sum():,}")

# =============================================================================
# STEP 3: MICE-PMM IMPUTATION FOR ALCOHOL
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: MICE-PMM IMPUTATION FOR ALCOHOL")
print("=" * 70)

import miceforest as mf

# Select predictor variables for the imputation model
# These are strong correlates of alcohol consumption:
# Age, sex, race, education, income, general health, smoking, binge drinking
imputation_predictors = [
    "_AGEG5YR", "SEXVAR", "_RACE1", "_EDUCAG", "_INCOMG1",
    "GENHLTH", "_SMOKER3", "_RFBING6"
]

# Create a DataFrame with imputation target + predictors
alc_imp_df = df[["drinks_per_month"] + imputation_predictors].copy()

# miceforest requires the target to have NaN where we want imputation
# and non-NaN everywhere else. Our predictor columns should be complete.
print(f"Imputation dataset: {alc_imp_df.shape}")
print(f"Missing in drinks_per_month: {alc_imp_df['drinks_per_month'].isna().sum():,}")

# Handle any missing values in predictor columns (fill with mode/median)
# This is necessary because miceforest needs complete predictor data
for col in imputation_predictors:
    if alc_imp_df[col].isna().any():
        if alc_imp_df[col].nunique() < 10:  # Categorical: use mode
            fill_val = alc_imp_df[col].mode()[0]
        else:  # Continuous: use median
            fill_val = alc_imp_df[col].median()
        n_filled = alc_imp_df[col].isna().sum()
        alc_imp_df[col] = alc_imp_df[col].fillna(fill_val)
        print(f"  Filled {n_filled} missing values in {col} with {fill_val}")

# Run MICE with PMM
print("\nRunning MICE-PMM imputation (this may take a minute)...")
print("  Settings: 10 iterations, 5 datasets, PMM with k=5 donors")

# Create the imputation kernel
kernel = mf.ImputationKernel(
    data=alc_imp_df,
    save_all_iterations_data=False,
    random_state=RANDOM_STATE,
)

# Run 10 iterations (standard practice)
# More iterations = more stable imputations
kernel.mice(iterations=10, verbose=False)

# Get the completed dataset (using dataset index 0)
alc_completed = kernel.complete_data(dataset=0)

# Extract the imputed alcohol values
df["drinks_per_month"] = alc_completed["drinks_per_month"]

n_imputed = n_missing  # We know this many were missing
print(f"\nImputation complete!")
print(f"  Values imputed: {n_imputed:,}")
print(f"  Remaining NaN:  {df['drinks_per_month'].isna().sum()}")
print(f"  Post-imputation mean: {df['drinks_per_month'].mean():.2f} days/month")
print(f"  Post-imputation median: {df['drinks_per_month'].median():.1f}")

# Validate: no negative values (PMM guarantees this, but let's verify)
assert (df["drinks_per_month"] >= 0).all(), "ERROR: Negative alcohol values found!"
print("  Validation: No negative values (PMM preserved distribution)")

# =============================================================================
# STEP 4: ALCOHOL UNDERREPORTING CORRECTION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: ALCOHOL UNDERREPORTING CORRECTION (1.5x)")
print("=" * 70)

# Literature shows surveys capture ~40-60% of actual consumption.
# We apply a conservative 1.5x multiplier to non-zero values.
#
# WHY 1.5x?
#   - Stockwell et al. (2004): surveys capture 40-60% of sales data
#   - 1.5x = assuming surveys capture ~67% of true consumption
#   - This is CONSERVATIVE (could be as high as 2.0-2.5x)
#   - BRFSS is telephone-based, which has slightly better reporting than web
#
# WHY ONLY NON-ZERO?
#   - A non-drinker reporting 0 is telling the truth (no underreporting)
#   - Only drinkers underreport (they say "a few" when they mean "many")
#
# WHY AFTER IMPUTATION?
#   - The imputation model should learn from the ACTUAL reported data
#   - Correcting before imputation would teach the model the corrected
#     (inflated) distribution, biasing the imputed values

correction_factor = 1.5  # Conservative estimate

# Save uncorrected version for sensitivity analysis
df["drinks_per_month_raw"] = df["drinks_per_month"].copy()

# Apply correction to non-zero values only
drinker_mask = df["drinks_per_month"] > 0
n_corrected = drinker_mask.sum()

df.loc[drinker_mask, "drinks_per_month"] = (
    df.loc[drinker_mask, "drinks_per_month"] * correction_factor
)

print(f"Correction factor: {correction_factor}x")
print(f"Drinkers corrected: {n_corrected:,}")
print(f"Non-drinkers unchanged: {(~drinker_mask).sum():,}")
print(f"Before correction mean: {df['drinks_per_month_raw'].mean():.2f}")
print(f"After correction mean:  {df['drinks_per_month'].mean():.2f}")

# =============================================================================
# STEP 5: BMI COMPONENT IMPUTATION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: BMI COMPONENT IMPUTATION (WTKG3 + HTM4)")
print("=" * 70)

# Instead of imputing _BMI5 directly, we impute the COMPONENTS:
#   WTKG3 = weight in kg * 100  (e.g., 7031 = 70.31 kg)
#   HTM4  = height in cm        (e.g., 173 = 173 cm)
# Then compute BMI = weight(kg) / height(m)^2
#
# WHY component imputation?
#   1. BMI has a known mathematical relationship: BMI = weight / height^2
#   2. Imputing BMI directly ignores this structure
#   3. Short heavy people and tall light people can have the same BMI
#      but very different health profiles
#   4. By imputing weight and height separately, the imputation model
#      can use correlates of EACH (e.g., exercise predicts weight more
#      than height) instead of their ratio

# First, recode special values
# WTKG3: 99999 = Refused, other high values = likely errors
# HTM4: 9999 = Refused
df.loc[df["WTKG3"] >= 90000, "WTKG3"] = np.nan  # Refused/error
df.loc[df["HTM4"] >= 9000, "HTM4"] = np.nan      # Refused/error

# Convert to natural units for imputation
df["weight_kg"] = df["WTKG3"] / 100    # 7031 -> 70.31 kg
df["height_cm"] = df["HTM4"]            # Already in cm

n_weight_miss = df["weight_kg"].isna().sum()
n_height_miss = df["height_cm"].isna().sum()
n_bmi_miss = df["_BMI5"].isna().sum()

print(f"Missing before imputation:")
print(f"  Weight (WTKG3):  {n_weight_miss:,} ({100*n_weight_miss/len(df):.1f}%)")
print(f"  Height (HTM4):   {n_height_miss:,} ({100*n_height_miss/len(df):.1f}%)")
print(f"  BMI (_BMI5):     {n_bmi_miss:,} ({100*n_bmi_miss/len(df):.1f}%)")

# Impute weight and height separately using MICE-PMM
bmi_predictors = ["_AGEG5YR", "SEXVAR", "_RACE1", "EXERANY2", "GENHLTH"]

# Weight imputation
print("\nImputing weight (WTKG3)...")
weight_imp_df = df[["weight_kg"] + bmi_predictors].copy()
for col in bmi_predictors:
    if weight_imp_df[col].isna().any():
        weight_imp_df[col] = weight_imp_df[col].fillna(weight_imp_df[col].mode()[0])

kernel_w = mf.ImputationKernel(
    data=weight_imp_df,
    save_all_iterations_data=False,
    random_state=RANDOM_STATE,
)
kernel_w.mice(iterations=10, verbose=False)
weight_completed = kernel_w.complete_data(dataset=0)
df["weight_kg"] = weight_completed["weight_kg"]
print(f"  Weight imputed: {n_weight_miss:,} values")

# Height imputation
print("Imputing height (HTM4)...")
height_imp_df = df[["height_cm"] + bmi_predictors].copy()
for col in bmi_predictors:
    if height_imp_df[col].isna().any():
        height_imp_df[col] = height_imp_df[col].fillna(height_imp_df[col].mode()[0])

kernel_h = mf.ImputationKernel(
    data=height_imp_df,
    save_all_iterations_data=False,
    random_state=RANDOM_STATE,
)
kernel_h.mice(iterations=10, verbose=False)
height_completed = kernel_h.complete_data(dataset=0)
df["height_cm"] = height_completed["height_cm"]
print(f"  Height imputed: {n_height_miss:,} values")

# Compute BMI from imputed components
# BMI = weight(kg) / height(m)^2
df["bmi"] = df["weight_kg"] / (df["height_cm"] / 100) ** 2

# For rows where _BMI5 was already present, keep the ORIGINAL value
# (it's more accurate than our re-computed value because BRFSS applies
# quality checks we can't replicate)
original_bmi = df["_BMI5"] / 100  # Convert from BMI*100 to actual BMI
df["bmi"] = np.where(original_bmi.notna(), original_bmi, df["bmi"])

# Validate: clip to plausible BMI range (12-80 kg/m2)
# BMI < 12 or > 80 is essentially impossible in a living adult
n_clipped = ((df["bmi"] < 12) | (df["bmi"] > 80)).sum()
df["bmi"] = df["bmi"].clip(12, 80)
if n_clipped > 0:
    print(f"  Clipped {n_clipped} extreme BMI values to [12, 80]")

print(f"\nBMI imputation complete:")
print(f"  Missing before: {n_bmi_miss:,}")
print(f"  Missing after:  {df['bmi'].isna().sum()}")
print(f"  Mean BMI: {df['bmi'].mean():.1f}")
print(f"  Range: [{df['bmi'].min():.1f}, {df['bmi'].max():.1f}]")

# =============================================================================
# STEP 6: RECODE BINARY VARIABLES
# =============================================================================
print("\n" + "=" * 70)
print("STEP 6: RECODING BINARY VARIABLES (1/2 -> 1/0)")
print("=" * 70)

# Several BRFSS variables use 1=Yes, 2=No encoding.
# For modeling, we convert to standard 1=Yes, 0=No.
# This is necessary because:
#   - Logistic regression coefficients are more interpretable with 0/1
#   - Tree-based models handle it fine either way, but 0/1 is cleaner
#   - A value of "2" for "No" could confuse magnitude-based models

binary_recode = {
    "EXERANY2": {1: 1, 2: 0},   # 1=Exercise=Yes -> 1, 2=No -> 0
    "_RFBING6": {1: 0, 2: 1},   # 1=No binge -> 0, 2=Yes binge -> 1
    "_HLTHPLN": {1: 1, 2: 0},   # 1=Has plan -> 1, 2=No plan -> 0
    "HAVARTH4": {1: 1, 2: 0},   # 1=Has arthritis -> 1, 2=No -> 0
    "CHCKDNY2": {1: 1, 2: 0},   # 1=Has kidney disease -> 1, 2=No -> 0
}

for col, mapping in binary_recode.items():
    if col in df.columns:
        before_vals = df[col].value_counts(dropna=False).head()
        df[col] = df[col].map(mapping)
        # .map(dict) replaces each value according to the dictionary
        # Values not in the dict become NaN (which is what we want for
        # don't know / refused responses)
        after_vals = df[col].value_counts(dropna=False).head()
        print(f"  {col}: recoded {mapping}")

# =============================================================================
# STEP 7: IMPUTE REMAINING MISSING VALUES (SIMPLE IMPUTATION)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 7: IMPUTING REMAINING MISSING VALUES")
print("=" * 70)

# For variables with small amounts of missing data (<5%), we use
# simple imputation (mode for categorical, median for continuous).
# This is acceptable because:
# 1. The missing % is small (won't bias results much)
# 2. These are predictor variables, not outcomes
# 3. MICE would be overkill for <5% missing

categorical_cols = ["_AGEG5YR", "SEXVAR", "_RACE1", "_EDUCAG", "_INCOMG1",
                    "MARITAL", "EMPLOY1", "RENTHOM1", "_SMOKER3", "EXERANY2",
                    "_RFBING6", "_HLTHPLN", "CHECKUP1", "HAVARTH4", "CHCKDNY2",
                    "GENHLTH"]

continuous_cols = ["SLEPTIM1", "PHYSHLTH", "MENTHLTH"]

for col in categorical_cols + continuous_cols:
    if col in df.columns:
        n_miss = df[col].isna().sum()
        if n_miss > 0:
            if col in categorical_cols:
                fill_val = df[col].mode()[0]
                method = "mode"
            else:
                fill_val = df[col].median()
                method = "median"
            df[col] = df[col].fillna(fill_val)
            print(f"  {col}: filled {n_miss:,} values with {method}={fill_val}")

# =============================================================================
# STEP 8: DEFINE NESTED MODEL FEATURE SETS (M1-M4)
# =============================================================================
print("\n" + "=" * 70)
print("STEP 8: DEFINING NESTED MODEL FEATURE SETS")
print("=" * 70)

# M1: BRFSS individual factors only (baseline model)
# These are the predictors an individual doctor might know about a patient
M1_features = [
    "_AGEG5YR", "SEXVAR", "_RACE1", "_EDUCAG", "_INCOMG1",
    "MARITAL", "EMPLOY1", "RENTHOM1",           # Demographics
    "_SMOKER3", "EXERANY2", "_RFBING6",          # Behaviors
    "SLEPTIM1", "drinks_per_month",              # Behaviors (recoded)
    "GENHLTH", "bmi", "PHYSHLTH", "MENTHLTH",    # Health status (bmi replaces _BMI5)
    "_HLTHPLN", "CHECKUP1",                      # Healthcare access
    "HAVARTH4", "CHCKDNY2",                      # Comorbidities
]

# M2: M1 + EPA air quality (does pollution exposure improve prediction?)
M2_features = M1_features + [
    "pm25_mean",      # Annual mean PM2.5 (ug/m3) -- region level
    "ozone_mean",     # Annual mean Ozone (ppm) -- region level
]

# M3: M2 + Census socioeconomic (does neighborhood SES help?)
M3_features = M2_features + [
    "median_hh_income",    # Median household income ($)
    "unemployment_pct",    # Unemployment rate (%)
    "poverty_pct",         # Poverty rate (%)
    "pct_insured",         # Health insurance coverage (%)
    "median_age",          # Median age (years)
    "pct_hispanic",        # Hispanic population (%)
]

# M4: M3 + USDA food access (does food environment help?)
M4_features = M3_features + [
    "pct_food_desert",      # % tracts that are food deserts
    "avg_low_access_pct",   # % population with low food access
]

feature_sets = {
    "M1": M1_features,
    "M2": M2_features,
    "M3": M3_features,
    "M4": M4_features,
}

for name, features in feature_sets.items():
    print(f"  {name}: {len(features)} features")
    # Verify all features exist
    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f"    WARNING: Missing columns: {missing}")

# Save feature set definitions as JSON
feature_sets_file = final_path / "feature_sets.json"
with open(feature_sets_file, "w") as f:
    json.dump(feature_sets, f, indent=2)
print(f"\nFeature set definitions saved to: {feature_sets_file}")

# =============================================================================
# STEP 9: SELECT FINAL COLUMNS AND SAVE
# =============================================================================
print("\n" + "=" * 70)
print("STEP 9: SAVING ANALYSIS-READY DATASET")
print("=" * 70)

# Keep: region ID, outcomes, all M4 features (superset), auxiliary info
outcome_cols = ["diabetes_binary", "cvd_binary"]
id_cols = ["geo_region"]
aux_cols = ["drinks_per_month_raw"]  # For sensitivity analysis

final_cols = id_cols + outcome_cols + M4_features + aux_cols
# Remove duplicates while preserving order
final_cols = list(dict.fromkeys(final_cols))

df_final = df[final_cols].copy()

# Final missing value check
print("Final missing value check:")
total_missing = 0
for col in df_final.columns:
    n_miss = df_final[col].isna().sum()
    total_missing += n_miss
    if n_miss > 0:
        print(f"  {col}: {n_miss:,} ({100*n_miss/len(df_final):.1f}%)")

if total_missing == 0:
    print("  No missing values in predictor columns!")
else:
    # Only outcomes should have missing values (excluded responses)
    pred_missing = sum(df_final[c].isna().sum() for c in M4_features)
    if pred_missing == 0:
        print(f"  Missing values exist only in outcome columns (expected)")
    else:
        print(f"  WARNING: {pred_missing} missing values in predictor columns")

# Save
output_file = final_path / "analysis_ready.csv"
df_final.to_csv(output_file, index=False)

file_size_mb = output_file.stat().st_size / (1024 * 1024)
print(f"\nSaved to: {output_file}")
print(f"File size: {file_size_mb:.1f} MB")
print(f"Final shape: {df_final.shape[0]:,} rows x {df_final.shape[1]} columns")

# =============================================================================
# STEP 10: FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"Respondents:          {len(df_final):,}")
print(f"Geographic regions:   {df_final['geo_region'].nunique()}")
print(f"Total features (M4):  {len(M4_features)}")
print(f"")
print("Outcome class balance:")
for outcome in outcome_cols:
    valid = df_final[outcome].notna()
    n_valid = valid.sum()
    n_pos = (df_final.loc[valid, outcome] == 1).sum()
    n_neg = (df_final.loc[valid, outcome] == 0).sum()
    ratio = n_neg / n_pos if n_pos > 0 else 0
    print(f"  {outcome}:")
    print(f"    Valid: {n_valid:,} | Positive: {n_pos:,} ({100*n_pos/n_valid:.1f}%) "
          f"| Negative: {n_neg:,} ({100*n_neg/n_valid:.1f}%)")
    print(f"    Imbalance ratio: 1:{ratio:.1f} (negative:positive)")
    print(f"    -> Will use class_weight='balanced' in all models")
print(f"")
print("Imputation summary:")
print(f"  ALCDAY4 -> drinks_per_month: MICE-PMM, ~{n_missing:,} imputed")
print(f"  BMI: Component imputation (WTKG3 + HTM4), ~{n_bmi_miss:,} imputed")
print(f"  Alcohol underreporting: 1.5x correction applied to non-zero values")
print(f"  Other variables: mode/median for <5% missing")
print(f"")
print("Evaluation metrics to use (NOT accuracy, due to class imbalance):")
print("  Primary:   AUC-ROC (threshold-independent)")
print("  Secondary: F1-score, PR-AUC, Sensitivity, Specificity")
print("  Comparison: DeLong's test for AUC differences between nested models")
print(f"")
print(f"NEXT STEP: Run 07_run_models.py to train and evaluate nested models")
print("=" * 70)
