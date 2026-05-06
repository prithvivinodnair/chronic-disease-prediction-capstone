"""
04_process_usda.py -- Clean and prepare USDA Food Access data for Texas
======================================================================

PURPOSE:
  Load the USDA Food Access Research Atlas data, filter to Texas,
  aggregate from census tract level to county level, and save a clean
  county-level file with food environment indicators.

INPUT:  data/raw/Food Access Research Atlas.csv (45 MB, 72K+ tracts, all US)
OUTPUT: data/processed/usda_texas_county_2022.csv (254 rows, one per TX county)

WHAT IS FOOD ACCESS DATA?
  The USDA Food Access Research Atlas measures how easy or hard it is for
  Americans to access affordable, nutritious food. It identifies "food
  deserts" -- areas where people have limited access to supermarkets.

  The data is at the CENSUS TRACT level (small neighborhoods of ~4,000
  people). Since our analysis is at the county level, we aggregate tract
  data to counties using population-weighted averages.

KEY CONCEPTS:
  - Food Desert: A low-income area where a significant number of residents
    are far from a supermarket (>1 mile urban / >10 miles rural)
  - LILA: Low Income, Low Access -- the Census Bureau's definition
  - SNAP: Supplemental Nutrition Assistance Program (food stamps)
  - Pop2010: Census 2010 population (used for weighting)

NOTE ON DATA YEAR:
  The Food Access Research Atlas uses 2019 data (latest available from USDA).
  While our BRFSS and EPA data are from 2022, food access patterns change
  slowly -- supermarket locations and neighborhood income levels are fairly
  stable over 3 years. This temporal mismatch is a known limitation but
  is acceptable for our analysis.
"""

import pandas as pd
import numpy as np
import yaml
from pathlib import Path

# =============================================================================
# STEP 0: CONFIGURATION
# =============================================================================
project_root = Path(__file__).resolve().parent.parent
with open(project_root / "config" / "config.yaml", "r") as f:
    config = yaml.safe_load(f)

raw_data_path = project_root / config["paths"]["raw_data"]
processed_data_path = project_root / config["paths"]["processed_data"]
processed_data_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# STEP 1: LOAD USDA DATA
# =============================================================================
print("=" * 70)
print("STEP 1: LOADING USDA FOOD ACCESS RESEARCH ATLAS")
print("=" * 70)

usda_file = raw_data_path / config["data_files"]["usda"]
print(f"Loading {usda_file}...")

usda = pd.read_csv(usda_file, low_memory=False)
print(f"Loaded {len(usda):,} census tracts nationwide")
print(f"Columns: {len(usda.columns)}")

# =============================================================================
# STEP 2: FILTER TO TEXAS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: FILTERING TO TEXAS")
print("=" * 70)

# The "State" column contains the full state name (e.g., "Texas")
usda_tx = usda[usda["State"] == "Texas"].copy()
print(f"Texas census tracts: {len(usda_tx):,}")

# Free memory
del usda

# =============================================================================
# STEP 3: EXTRACT COUNTY FIPS AND SELECT VARIABLES
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: EXTRACTING COUNTY FIPS AND KEY VARIABLES")
print("=" * 70)

# CensusTract is the full 11-digit FIPS code for each census tract.
# Example: "48201210100" where:
#   48    = Texas state FIPS
#   201   = County FIPS (Harris County)
#   210100 = Census tract within that county
#
# The first 5 digits are the county FIPS, which we use for aggregation.

usda_tx["county_fips"] = usda_tx["CensusTract"].astype(str).str[:5]
# .str[:5] takes the first 5 characters of each string

n_counties = usda_tx["county_fips"].nunique()
print(f"Unique Texas counties in USDA data: {n_counties}")

# Select the key variables we need for our analysis
# Each of these tells us something about food access in the neighborhood:

key_vars = [
    "county_fips",
    "County",           # County name (for reference)
    "Pop2010",          # 2010 Census population (for weighting)
    "Urban",            # 1 if urban tract, 0 if rural
    "LILATracts_1And10",# 1 if tract is a food desert (low income + low access)
                        # Using the 1-mile (urban) / 10-mile (rural) definition
    "PovertyRate",      # Tract-level poverty rate (%)
    "MedianFamilyIncome", # Tract-level median family income ($)
    "TractSNAP",        # 1 if high SNAP participation in tract
]

# Check which variables exist
available_vars = [v for v in key_vars if v in usda_tx.columns]
missing_vars = [v for v in key_vars if v not in usda_tx.columns]
if missing_vars:
    print(f"WARNING: Missing USDA variables: {missing_vars}")
print(f"Available key variables: {len(available_vars)}")

# Also look for low-access population share variables
access_vars = [c for c in usda_tx.columns if "lapop" in c.lower() or "lalowi" in c.lower()]
print(f"Low-access population variables found: {access_vars[:10]}")

# Add lapop1share if available (share of tract pop with low access at 1 mile)
if "lapop1share" in usda_tx.columns:
    available_vars.append("lapop1share")
elif "LAPOP1Share" in usda_tx.columns:
    available_vars.append("LAPOP1Share")

usda_selected = usda_tx[available_vars].copy()

# --- Clean data types ---
# USDA data sometimes has "NULL" as a string instead of NaN
for col in usda_selected.columns:
    if usda_selected[col].dtype == object:
        # Replace "NULL" string with actual NaN
        usda_selected[col] = usda_selected[col].replace("NULL", np.nan)

# Convert numeric columns
numeric_cols = ["Pop2010", "Urban", "LILATracts_1And10", "PovertyRate",
                "MedianFamilyIncome", "TractSNAP"]
for col in numeric_cols:
    if col in usda_selected.columns:
        usda_selected[col] = pd.to_numeric(usda_selected[col], errors="coerce")

# Also convert lapop share columns
for col in usda_selected.columns:
    if "lapop" in col.lower() or "lalowi" in col.lower():
        usda_selected[col] = pd.to_numeric(usda_selected[col], errors="coerce")

print(f"\nTract-level data shape: {usda_selected.shape}")
print(f"Missing values:")
for col in usda_selected.columns:
    n_miss = usda_selected[col].isna().sum()
    if n_miss > 0:
        print(f"  {col}: {n_miss:,} ({100*n_miss/len(usda_selected):.1f}%)")

# =============================================================================
# STEP 4: AGGREGATE TO COUNTY LEVEL
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: AGGREGATING TO COUNTY LEVEL")
print("=" * 70)

# We aggregate census tract data to the county level.
# For most variables, we use POPULATION-WEIGHTED means because tracts
# within a county vary enormously in population. A tract with 10,000
# people should influence the county average more than one with 500.
#
# The exception is LILATracts_1And10, where we take the SIMPLE MEAN
# because it's already a binary flag (0/1) for each tract. The mean
# gives us the proportion of tracts that are food deserts.

def weighted_mean(group, value_col, weight_col):
    """
    Compute population-weighted mean within a group.

    Parameters:
        group: DataFrame group (one county's tracts)
        value_col: Column name of the value to average
        weight_col: Column name of the population weights

    Returns:
        Weighted mean, or NaN if no valid data

    Example:
        Tract A: poverty=20%, population=5000
        Tract B: poverty=10%, population=15000
        Simple mean: (20 + 10) / 2 = 15%
        Weighted mean: (20*5000 + 10*15000) / (5000+15000) = 12.5%

        The weighted mean better represents the county because most
        people (15,000) live in the lower-poverty tract.
    """
    valid = group[[value_col, weight_col]].dropna()
    if len(valid) == 0 or valid[weight_col].sum() == 0:
        return np.nan
    return np.average(valid[value_col], weights=valid[weight_col])


# Perform county-level aggregation
county_agg = []

for fips, group in usda_selected.groupby("county_fips"):
    row = {"county_fips": fips}

    # Number of tracts in this county
    row["n_tracts"] = len(group)

    # Percentage of tracts that are food deserts (simple mean of binary flag)
    if "LILATracts_1And10" in group.columns:
        row["pct_food_desert"] = group["LILATracts_1And10"].mean() * 100
        # mean of 0/1 values gives the proportion; multiply by 100 for percentage

    # Population-weighted poverty rate
    if "PovertyRate" in group.columns:
        row["avg_poverty_rate"] = weighted_mean(group, "PovertyRate", "Pop2010")

    # Population-weighted urban percentage
    if "Urban" in group.columns:
        row["pct_urban"] = weighted_mean(group, "Urban", "Pop2010") * 100

    # Low access population share (pop-weighted)
    lapop_col = None
    for c in group.columns:
        if "lapop1share" in c.lower():
            lapop_col = c
            break
    if lapop_col:
        row["avg_low_access_pct"] = weighted_mean(group, lapop_col, "Pop2010")
        # lapop1share is already in percentage form (0-100), no need to multiply

    # Total county population (sum of tract populations)
    if "Pop2010" in group.columns:
        row["county_pop_2010"] = group["Pop2010"].sum()

    county_agg.append(row)

usda_county = pd.DataFrame(county_agg)
print(f"Aggregated to {len(usda_county)} counties")

# =============================================================================
# STEP 5: DATA QUALITY
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: DATA QUALITY")
print("=" * 70)

print(f"\nCounty-level variables:")
for col in usda_county.select_dtypes(include=[np.number]).columns:
    valid = usda_county[col].notna().sum()
    mean_val = usda_county[col].mean()
    min_val = usda_county[col].min()
    max_val = usda_county[col].max()
    print(f"  {col:25s}: {valid} valid, mean={mean_val:.1f}, "
          f"range=[{min_val:.1f}, {max_val:.1f}]")

# Show some interesting patterns
print("\nFood desert statistics:")
print(f"  Counties with >50% food desert tracts: "
      f"{(usda_county['pct_food_desert'] > 50).sum()}")
print(f"  Counties with 0% food desert tracts: "
      f"{(usda_county['pct_food_desert'] == 0).sum()}")
print(f"  Overall mean food desert %: {usda_county['pct_food_desert'].mean():.1f}%")

# =============================================================================
# STEP 6: SAVE
# =============================================================================
print("\n" + "=" * 70)
print("STEP 6: SAVING PROCESSED DATA")
print("=" * 70)

output_file = processed_data_path / "usda_texas_county_2022.csv"
usda_county.to_csv(output_file, index=False)

file_size_kb = output_file.stat().st_size / 1024
print(f"Saved to: {output_file}")
print(f"File size: {file_size_kb:.1f} KB")
print(f"Final shape: {usda_county.shape[0]} rows x {usda_county.shape[1]} columns")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"Texas counties: {len(usda_county)}")
print(f"Census tracts processed: {len(usda_selected):,}")
print(f"")
print("Variables extracted (county-level):")
print(f"  pct_food_desert:    % of tracts that are food deserts")
print(f"  avg_poverty_rate:   Population-weighted mean tract poverty rate")
print(f"  pct_urban:          Population-weighted urban percentage")
print(f"  avg_low_access_pct: Population-weighted low food access share")
print(f"  n_tracts:           Number of census tracts in county")
print(f"  county_pop_2010:    Total 2010 population")
print(f"")
print(f"NEXT STEP: Run 05_merge_all.py")
print("=" * 70)
