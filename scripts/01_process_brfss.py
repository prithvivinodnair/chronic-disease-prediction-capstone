"""
01_process_brfss.py — Clean and prepare BRFSS 2022 data for Texas
=================================================================

PURPOSE:
  Load the raw BRFSS 2022 survey file (SAS Transport .XPT format),
  filter to Texas respondents, extract geographic region codes,
  recode outcome variables (diabetes and CVD) into binary 0/1,
  select predictor columns, and save a clean CSV.

INPUT:  data/raw/LLCP2022.XPT   (1.1 GB, 445K+ US respondents, 328 columns)
OUTPUT: data/processed/brfss_texas_2022.csv

WHAT IS BRFSS?
  The Behavioral Risk Factor Surveillance System is the largest continuously
  conducted health survey in the world. The CDC collects data from 400,000+
  US adults annually via telephone interviews. Each row is one person's
  responses about their health behaviors, chronic conditions, demographics,
  and preventive services.

GEOGRAPHIC LINKING STRATEGY:
  The public-use BRFSS file does NOT include county FIPS codes (_CNTY is
  only in the restricted-access file). Instead, we use the _STSTR variable
  (sample design stratification variable) to extract geographic region codes.

  _STSTR format for Texas: "48RRRSS" where:
    - "48"  = Texas state FIPS code
    - "RRR" = 3-digit code, first digit is phone type (1=landline, 2=cell),
              last 2 digits are the geographic region (01-25)
    - "SS"  = substrata (1 or 2, further sampling division)

  By extracting the last 2 digits of the region code, we get 25 distinct
  geographic regions across Texas. These regions are groups of counties
  designed by Texas DSHS for representative sampling. Each region has
  466-1057 respondents — excellent sample sizes for analysis.

  We will later map these 25 regions to county groups so we can assign
  averaged environmental data (EPA air quality, Census SES, USDA food access)
  to each respondent based on which region they live in.
"""

# =============================================================================
# IMPORTS
# =============================================================================
import pandas as pd    # Data manipulation library (DataFrames, reading files)
import numpy as np     # Numerical operations (NaN handling, math)
import yaml            # Read YAML configuration files
from pathlib import Path  # Modern path handling (cross-platform)

# =============================================================================
# STEP 0: LOAD CONFIGURATION
# =============================================================================
# We read project settings from config.yaml so all scripts use the same
# variable names, file paths, and parameters. This avoids hard-coding values
# throughout the codebase.

# Path(__file__) gives the path of THIS script.
# .resolve() makes it absolute.
# .parent gives the "scripts/" directory.
# .parent again gives the project root.
project_root = Path(__file__).resolve().parent.parent

# Open and parse the YAML config file
with open(project_root / "config" / "config.yaml", "r") as f:
    config = yaml.safe_load(f)
    # yaml.safe_load() reads the YAML text and converts it into a Python
    # dictionary. "safe" means it won't execute arbitrary Python code that
    # could be embedded in the YAML — a security best practice.

# Extract paths from config
raw_data_path = project_root / config["paths"]["raw_data"]
processed_data_path = project_root / config["paths"]["processed_data"]

# Ensure output directory exists
processed_data_path.mkdir(parents=True, exist_ok=True)
# parents=True: create parent directories if needed
# exist_ok=True: don't error if directory already exists

print("=" * 70)
print("STEP 1: LOADING RAW BRFSS DATA")
print("=" * 70)

# =============================================================================
# STEP 1: LOAD THE RAW BRFSS FILE
# =============================================================================
# The BRFSS is distributed as a SAS Transport file (.XPT), which is a binary
# format used by the SAS statistical software. pandas can read it directly
# using read_sas().
#
# Why .XPT and not .CSV?
#   SAS Transport is a standardized, compact format that preserves variable
#   names, types, and labels. The CDC uses it because it's an industry standard
#   in public health data distribution.

brfss_file = raw_data_path / config["data_files"]["brfss"]
print(f"Loading {brfss_file}...")
print("(This file is ~1.1 GB with 445,000+ records — may take 30-60 seconds)")

df = pd.read_sas(str(brfss_file), format="xport")
# format="xport" tells pandas this is a SAS Transport file (not SAS7BDAT)
# The result is a pandas DataFrame: each row = one survey respondent,
# each column = one survey question/derived variable.

print(f"Loaded {len(df):,} total US respondents with {len(df.columns)} variables")
# The :, format specifier adds commas to large numbers (e.g., 445,132)

# =============================================================================
# STEP 2: FILTER TO TEXAS RESPONDENTS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: FILTERING TO TEXAS")
print("=" * 70)

# _STATE is the FIPS code for each US state. Texas = 48.
# FIPS = Federal Information Processing Standards, a numbering system the
# US government uses to identify states and counties. Each state has a
# unique 2-digit code: Alabama=01, Alaska=02, ... Texas=48, ... Wyoming=56.

state_fips = config["brfss"]["state_fips"]  # 48 from config
texas_df = df[df["_STATE"] == state_fips].copy()
# df["_STATE"] == 48 creates a boolean Series (True/False for each row)
# df[boolean_series] keeps only the True rows
# .copy() creates an independent copy so changes to texas_df don't affect df

print(f"Texas respondents (_STATE == {state_fips}): {len(texas_df):,}")

# Free memory — the full US dataset is huge and we no longer need it
del df

# =============================================================================
# STEP 3: EXTRACT GEOGRAPHIC REGION FROM _STSTR
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: EXTRACTING GEOGRAPHIC REGIONS")
print("=" * 70)

# _STSTR is the stratification variable used in BRFSS's complex survey design.
# For Texas, it looks like: 481141, 482072, etc.
#
# Breaking down "481141":
#   48  = state FIPS (Texas)
#   1   = phone type (1=landline, 2=cellphone)
#   14  = geographic region number (region 14)
#   1   = substrata within that region
#
# We want just the geographic region (the "14" part in this example).
# This gives us 25 regions (numbered 01 through 25) that represent
# distinct geographic areas across Texas.

# First, convert the float to integer then to string for slicing
texas_df["ststr_str"] = texas_df["_STSTR"].astype(int).astype(str)
# astype(int): 481141.0 → 481141 (remove decimal from SAS float)
# astype(str): 481141 → "481141" (now we can slice characters)

# Extract the geographic region: characters at positions 3 and 4 (0-indexed)
# "481141" → positions: 0='4', 1='8', 2='1', 3='1', 4='4', 5='1'
# We want positions 3-4 = "14" = region 14
texas_df["geo_region"] = texas_df["ststr_str"].str[3:5].astype(int)
# .str[3:5] slices each string from index 3 up to (not including) 5
# .astype(int) converts "14" → 14, "01" → 1, etc.

# Report what we found
n_regions = texas_df["geo_region"].nunique()
print(f"Extracted {n_regions} unique geographic regions from _STSTR")
print(f"\nRespondents per region:")
region_counts = texas_df["geo_region"].value_counts().sort_index()
for region, count in region_counts.items():
    print(f"  Region {region:2d}: {count:,} respondents")

# =============================================================================
# STEP 4: RECODE OUTCOME VARIABLES
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: RECODING OUTCOME VARIABLES")
print("=" * 70)

# We need to convert the survey response codes into clean binary variables
# (0 = no disease, 1 = has disease). The raw BRFSS uses specific numeric
# codes that include "don't know", "refused", and other non-answer categories.

# --- DIABETES ---
# DIABETE4 raw values:
#   1 = Yes (told by doctor they have diabetes)
#   2 = Yes, but only during pregnancy (gestational diabetes)
#   3 = No
#   4 = No, pre-diabetes or borderline diabetes
#   7 = Don't know / Not sure
#   9 = Refused
#   BLANK = Missing
#
# Our recoding:
#   1 → 1 (has diabetes)
#   3 → 0 (does not have diabetes)
#   2, 4, 7, 9, BLANK → NaN (excluded from analysis)
#
# WHY exclude gestational diabetes (2)?
#   Gestational diabetes is pregnancy-related, temporary, and has different
#   risk factors than Type 2 diabetes, which is our target condition.
#
# WHY exclude pre-diabetes (4)?
#   Pre-diabetes is not a confirmed diagnosis. Including it would blur the
#   distinction between "has disease" and "doesn't have disease."

print("Recoding DIABETE4 -> diabetes_binary...")
texas_df["diabetes_binary"] = np.nan  # Start with all NaN

# np.where(condition, value_if_true, value_if_false) — vectorized if/else
# We do this in two steps for clarity:
texas_df.loc[texas_df["DIABETE4"] == 1, "diabetes_binary"] = 1  # Diabetes = Yes
texas_df.loc[texas_df["DIABETE4"] == 3, "diabetes_binary"] = 0  # Diabetes = No
# .loc[condition, column] = value: set specific cells based on condition.
# All other values (2, 4, 7, 9, NaN) remain as NaN and will be excluded.

diabetes_counts = texas_df["diabetes_binary"].value_counts(dropna=False)
diabetes_valid = texas_df["diabetes_binary"].notna().sum()
diabetes_positive = (texas_df["diabetes_binary"] == 1).sum()
print(f"  Valid responses: {diabetes_valid:,}")
print(f"  Diabetes = Yes: {diabetes_positive:,} ({100*diabetes_positive/diabetes_valid:.1f}%)")
print(f"  Diabetes = No:  {(texas_df['diabetes_binary']==0).sum():,}")
print(f"  Excluded (gestational/pre-diabetes/refused/missing): "
      f"{texas_df['diabetes_binary'].isna().sum():,}")

# --- CARDIOVASCULAR DISEASE (CVD) ---
# CVD is derived from TWO separate questions:
#   CVDINFR4: "Ever told you had a heart attack (myocardial infarction)?"
#   CVDCRHD4: "Ever told you had angina or coronary heart disease?"
#
# Raw values for both: 1=Yes, 2=No, 7=Don't know, 9=Refused, BLANK=Missing
#
# Our recoding: cvd_binary = 1 if EITHER condition is Yes, 0 if BOTH are No
# This matches the CDC's _MICHD derived variable (MI or CHD).

print("\nRecoding CVDINFR4 + CVDCRHD4 -> cvd_binary...")
texas_df["cvd_binary"] = np.nan

# A person has CVD if they answered Yes (1) to EITHER question
has_mi = texas_df["CVDINFR4"] == 1    # Had heart attack
has_chd = texas_df["CVDCRHD4"] == 1   # Had coronary heart disease
no_mi = texas_df["CVDINFR4"] == 2     # No heart attack
no_chd = texas_df["CVDCRHD4"] == 2    # No coronary heart disease

# CVD = 1 if heart attack OR coronary heart disease
texas_df.loc[has_mi | has_chd, "cvd_binary"] = 1
# The | operator means "OR" for boolean Series

# CVD = 0 only if BOTH answers are definitively "No"
texas_df.loc[no_mi & no_chd, "cvd_binary"] = 0
# The & operator means "AND" — both conditions must be True

# If either question has don't know/refused/missing and the other isn't Yes,
# the result stays NaN (excluded from analysis). This is conservative but
# prevents misclassifying uncertain cases.

cvd_valid = texas_df["cvd_binary"].notna().sum()
cvd_positive = (texas_df["cvd_binary"] == 1).sum()
print(f"  Valid responses: {cvd_valid:,}")
print(f"  CVD = Yes: {cvd_positive:,} ({100*cvd_positive/cvd_valid:.1f}%)")
print(f"  CVD = No:  {(texas_df['cvd_binary']==0).sum():,}")
print(f"  Excluded (don't know/refused/missing): "
      f"{texas_df['cvd_binary'].isna().sum():,}")

# =============================================================================
# STEP 5: SELECT PREDICTOR COLUMNS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: SELECTING PREDICTOR COLUMNS")
print("=" * 70)

# We select only the columns we need for modeling. The full BRFSS has 328
# columns, but most are about specific health topics (e.g., firearm storage,
# HIV testing) that aren't relevant to diabetes/CVD prediction.
#
# Our predictors fall into 4 categories:
#   1. Demographics: age, sex, race, education, income, marital status,
#      employment, home ownership — these are strong confounders that affect
#      both health behaviors AND disease risk.
#   2. Health behaviors: smoking, exercise, binge drinking, sleep, alcohol —
#      these are direct risk factors for chronic disease.
#   3. Health status: general health rating, BMI, physical/mental health days,
#      insurance, checkups — capture current health state.
#   4. Comorbidities: arthritis, kidney disease — related chronic conditions
#      that often co-occur with diabetes/CVD.

# Gather all predictor variable names from config
predictor_groups = config["brfss"]["predictors"]
all_predictors = []
for group_name, var_list in predictor_groups.items():
    all_predictors.extend(var_list)
    print(f"  {group_name}: {var_list}")

# Also gather auxiliary variables needed for imputation (not model predictors)
# WTKG3 = weight in kg x 100, HTM4 = height in cm
# These are used to impute _BMI5 via component imputation (impute weight and
# height separately, then compute BMI = weight / height^2) rather than
# imputing the derived BMI directly — a more principled statistical approach.
aux_vars = config["brfss"].get("imputation_auxiliary", [])
if aux_vars:
    print(f"  imputation_auxiliary: {aux_vars}")

# Define the columns we want in our output file
id_cols = ["geo_region"]                         # Geographic identifier
outcome_cols = ["diabetes_binary", "cvd_binary"]  # What we're predicting
# all_predictors already defined above            # What we're predicting with

# Combine all columns we want to keep
keep_cols = id_cols + outcome_cols + all_predictors + aux_vars
print(f"\nTotal columns to keep: {len(keep_cols)}")

# Verify all columns exist in the data
missing_cols = [c for c in all_predictors + aux_vars if c not in texas_df.columns]
if missing_cols:
    print(f"WARNING: These columns are missing from BRFSS: {missing_cols}")
else:
    print("All predictor and auxiliary columns found in dataset!")

# Select only the columns we need
texas_clean = texas_df[keep_cols].copy()

# =============================================================================
# STEP 6: BASIC DATA QUALITY REPORT
# =============================================================================
print("\n" + "=" * 70)
print("STEP 6: DATA QUALITY REPORT")
print("=" * 70)

print(f"\nDataset shape: {texas_clean.shape[0]:,} rows x {texas_clean.shape[1]} columns")

# Report missing values for each predictor
# Missing values in BRFSS typically come from:
#   - Respondent refused to answer (coded as 7 or 9 in raw data)
#   - Question not asked (skip pattern — e.g., alcohol questions skipped
#     for non-drinkers)
#   - Derived variable couldn't be calculated
print("\nMissing values per column:")
for col in texas_clean.columns:
    n_missing = texas_clean[col].isna().sum()
    pct_missing = 100 * n_missing / len(texas_clean)
    bar = "#" * int(pct_missing / 2)  # Simple visual bar
    print(f"  {col:20s}: {n_missing:5,} ({pct_missing:5.1f}%) {bar}")

# =============================================================================
# STEP 7: RECODE BRFSS SPECIAL VALUES TO NaN
# =============================================================================
print("\n" + "=" * 70)
print("STEP 7: RECODING SPECIAL VALUES")
print("=" * 70)

# Many BRFSS variables use special codes for non-informative responses:
#   7 or 77 or 777 = "Don't know / Not sure"
#   9 or 99 or 999 = "Refused"
#   BLANK           = "Not asked / Missing"
#
# These should be treated as missing data (NaN), not as real numeric values.
# If left as-is, they would corrupt calculations — imagine a "refused" code
# of 9 being treated as "9 hours of sleep" for SLEPTIM1!
#
# For each variable, we recode known "bad" values to NaN based on the
# BRFSS codebook.

recode_map = {
    # Variable: list of values to replace with NaN
    "GENHLTH":  [7, 9],      # 7=Don't know, 9=Refused (scale is 1-5)
    "EXERANY2": [7, 9],      # 7=Don't know, 9=Refused (1=Yes, 2=No)
    "CHECKUP1": [7, 9],      # 7=Don't know, 9=Refused
    "MARITAL":  [9],          # 9=Refused (1-6 are valid statuses)
    "EMPLOY1":  [9],          # 9=Refused
    "RENTHOM1": [7, 9],      # 7=Don't know, 9=Refused
    "SLEPTIM1": [77, 99],    # 77=Don't know, 99=Refused (1-24 hours valid)
    "PHYSHLTH": [77, 99],    # 77=Don't know, 99=Refused (0-30 days)
    "MENTHLTH": [77, 99],    # 77=Don't know, 99=Refused (0-30 days)
    "HAVARTH4": [7, 9],      # 7=Don't know, 9=Refused (1=Yes, 2=No)
    "CHCKDNY2": [7, 9],      # 7=Don't know, 9=Refused (1=Yes, 2=No)
    "ALCDAY4":  [777, 999],  # 777=Don't know, 999=Refused
}

for col, bad_values in recode_map.items():
    if col in texas_clean.columns:
        n_before = texas_clean[col].isna().sum()
        texas_clean[col] = texas_clean[col].replace(bad_values, np.nan)
        # .replace(list_of_values, np.nan) replaces each value in the list
        # with NaN throughout the column
        n_after = texas_clean[col].isna().sum()
        n_recoded = n_after - n_before
        if n_recoded > 0:
            print(f"  {col}: recoded {n_recoded:,} special values -> NaN")

# Also handle PHYSHLTH and MENTHLTH where 88 = "None" (0 days not good)
# The codebook says 88 means "none" which should be 0 for analysis
for col in ["PHYSHLTH", "MENTHLTH"]:
    if col in texas_clean.columns:
        n_88 = (texas_clean[col] == 88).sum()
        texas_clean[col] = texas_clean[col].replace(88, 0)
        if n_88 > 0:
            print(f"  {col}: recoded {n_88:,} values of 88 ('None') -> 0")

# =============================================================================
# STEP 8: SAVE PROCESSED FILE
# =============================================================================
print("\n" + "=" * 70)
print("STEP 8: SAVING PROCESSED DATA")
print("=" * 70)

output_file = processed_data_path / "brfss_texas_2022.csv"
texas_clean.to_csv(output_file, index=False)
# index=False: don't write the row numbers (0, 1, 2, ...) as a column
# The CSV will have a header row with column names, then one row per respondent

file_size_mb = output_file.stat().st_size / (1024 * 1024)
print(f"Saved to: {output_file}")
print(f"File size: {file_size_mb:.1f} MB")
print(f"Final shape: {texas_clean.shape[0]:,} rows x {texas_clean.shape[1]} columns")

# =============================================================================
# STEP 9: FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"Total US respondents in BRFSS 2022:    445,132")
print(f"Texas respondents:                     {len(texas_clean):,}")
print(f"Geographic regions:                    {texas_clean['geo_region'].nunique()}")
print(f"Predictor variables:                   {len(all_predictors)}")
print(f"")
print(f"OUTCOME: Diabetes")
print(f"  Valid cases:  {texas_clean['diabetes_binary'].notna().sum():,}")
print(f"  Positive:     {(texas_clean['diabetes_binary']==1).sum():,} "
      f"({100*(texas_clean['diabetes_binary']==1).sum()/texas_clean['diabetes_binary'].notna().sum():.1f}%)")
print(f"")
print(f"OUTCOME: Cardiovascular Disease (CVD)")
print(f"  Valid cases:  {texas_clean['cvd_binary'].notna().sum():,}")
print(f"  Positive:     {(texas_clean['cvd_binary']==1).sum():,} "
      f"({100*(texas_clean['cvd_binary']==1).sum()/texas_clean['cvd_binary'].notna().sum():.1f}%)")
print(f"")
print(f"NEXT STEP: Run 02_process_epa.py to process air quality data")
print("=" * 70)
