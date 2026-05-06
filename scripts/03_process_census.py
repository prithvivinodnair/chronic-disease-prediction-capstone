"""
03_process_census.py -- Clean and prepare Census ACS data for Texas
==================================================================

PURPOSE:
  Load the Census American Community Survey (ACS) 5-year estimate tables
  DP03 (economic characteristics) and DP05 (demographic characteristics),
  extract key socioeconomic variables for all 254 Texas counties, and
  save a merged county-level file.

INPUT:
  data/raw/ACSDP5Y2022.DP03-Data.csv (economic profile, standard format)
  data/raw/ACSDP5Y2023.DP05-*.csv     (demographic profile, TRANSPOSED format)

OUTPUT:
  data/processed/census_texas_county_2022.csv (254 rows, one per county)

WHAT IS ACS DATA?
  The American Community Survey is conducted by the US Census Bureau and
  collects detailed demographic, social, economic, and housing data.
  Unlike the decennial Census (every 10 years), ACS runs continuously
  and releases estimates annually.

  5-Year Estimates (what we use) combine 5 years of data for maximum
  reliability, especially for small geographies like counties. The
  2018-2022 estimates (DP03) and 2019-2023 estimates (DP05) have
  4 years of overlap, making them highly compatible.

WHY TWO DIFFERENT FILE FORMATS?
  DP03 was downloaded in "standard" format: rows = counties, columns = variables
  DP05 was downloaded in "transposed" format: rows = variables, columns = counties
  This is a common issue with Census data downloads. We handle both.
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
# STEP 1: PROCESS DP03 (ECONOMIC CHARACTERISTICS) -- STANDARD FORMAT
# =============================================================================
print("=" * 70)
print("STEP 1: PROCESSING DP03 (ECONOMIC CHARACTERISTICS)")
print("=" * 70)

# DP03 has a standard Census format:
# Row 0: Column codes (DP03_0001E, DP03_0001M, etc.)
# Row 1: Descriptive labels ("Estimate!!EMPLOYMENT STATUS!!...")
# Rows 2+: Actual data for each county
#
# The first data row (index 1 after header) contains the descriptive labels,
# which we need to skip.

dp03_file = raw_data_path / config["data_files"]["census_dp03"]
print(f"Loading {dp03_file}...")

# Read with the column codes as headers, skip the descriptive row
# skiprows=[1] means: read row 0 as header, skip row 1 (descriptive), read data from row 2+
dp03 = pd.read_csv(dp03_file, skiprows=[1], low_memory=False)
print(f"Loaded {len(dp03)} rows x {len(dp03.columns)} columns")

# The first row might still contain descriptive text ("Geography", etc.)
# Filter to only rows that look like real data (GEO_ID contains "US48")
dp03 = dp03[dp03["GEO_ID"].str.contains("US48", na=False)].copy()
print(f"After filtering to Texas counties: {len(dp03)} rows")

# Extract 5-digit county FIPS from GEO_ID
# "0500000US48001" -> "48001"
dp03["county_fips"] = dp03["GEO_ID"].str[-5:]
print(f"Sample county FIPS: {dp03['county_fips'].head(3).tolist()}")

# Select the specific variables we need
# These column codes come from the Census data dictionary:
#   DP03_0062E = Median household income (dollars)
#   DP03_0009E = Unemployment rate (percent of civilian labor force)
#   DP03_0119E = % families below poverty level
#   DP03_0095E = Total civilian noninstitutionalized population (denominator for insurance)
#   DP03_0096E = With health insurance coverage (numerator)

# Define the columns we want and their new names
dp03_vars = {
    "county_fips": "county_fips",
    "NAME": "county_name",
    "DP03_0062E": "median_hh_income",      # Median household income
    "DP03_0009PE": "unemployment_pct",      # Unemployment rate (PE = Percent Estimate)
    "DP03_0119PE": "poverty_pct",           # Poverty rate (families, PE = Percent Estimate)
    "DP03_0095E": "pop_for_insurance",      # Population base for insurance calc
    "DP03_0096E": "pop_with_insurance",     # Population with insurance
}

# Check which columns exist
available = {k: v for k, v in dp03_vars.items() if k in dp03.columns}
missing = {k: v for k, v in dp03_vars.items() if k not in dp03.columns}
if missing:
    print(f"WARNING: Missing DP03 columns: {list(missing.keys())}")

dp03_selected = dp03[list(available.keys())].rename(columns=available)
print(f"Selected {len(dp03_selected.columns)} columns from DP03")

# Clean numeric values
# Census data sometimes contains:
#   "(X)" = not applicable
#   "-"   = represents zero or rounds to zero
#   "N"   = data not available
#   "**"  = statistical significance marker
#   Values may have commas (e.g., "52,431")

numeric_cols = ["median_hh_income", "unemployment_pct", "poverty_pct",
                "pop_for_insurance", "pop_with_insurance"]

for col in numeric_cols:
    if col in dp03_selected.columns:
        # Replace non-numeric markers with NaN, then convert to float
        dp03_selected[col] = (
            dp03_selected[col]
            .astype(str)                          # Ensure string type
            .str.replace(",", "", regex=False)     # Remove commas
            .str.replace("(X)", "", regex=False)   # Remove not-applicable
            .str.replace("**", "", regex=False)    # Remove significance markers
            .str.replace("N", "", regex=False)     # Remove not-available
            .str.replace("-", "", regex=False)     # Remove dash
            .str.strip()                           # Remove whitespace
        )
        # Convert to numeric (non-convertible values become NaN)
        dp03_selected[col] = pd.to_numeric(dp03_selected[col], errors="coerce")
        # errors="coerce" means: if a value can't be converted to a number,
        # make it NaN instead of raising an error

# Compute health insurance percentage
# pct_insured = (population with insurance / total population) * 100
if "pop_for_insurance" in dp03_selected.columns and "pop_with_insurance" in dp03_selected.columns:
    dp03_selected["pct_insured"] = (
        dp03_selected["pop_with_insurance"] / dp03_selected["pop_for_insurance"] * 100
    )
    # Drop the raw count columns (we only need the percentage)
    dp03_selected = dp03_selected.drop(columns=["pop_for_insurance", "pop_with_insurance"])

print("\nDP03 summary:")
for col in dp03_selected.select_dtypes(include=[np.number]).columns:
    valid = dp03_selected[col].notna().sum()
    print(f"  {col:25s}: {valid} valid values, "
          f"mean={dp03_selected[col].mean():.1f}")

# =============================================================================
# STEP 2: PROCESS DP05 (DEMOGRAPHIC CHARACTERISTICS) -- TRANSPOSED FORMAT
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: PROCESSING DP05 (DEMOGRAPHICS) -- TRANSPOSED FORMAT")
print("=" * 70)

# DP05 is in a TRANSPOSED format:
#   Column 0: "Label (Grouping)" -- row labels like "Total population"
#   Columns 1+: "Anderson County, Texas!!Estimate", "Anderson County, Texas!!Margin of Error", etc.
#
# Each county has 4 columns: Estimate, Margin of Error, Percent, Percent Margin of Error
# We need to:
#   1. Identify which rows contain our target variables
#   2. For each county, extract the Estimate or Percent value
#   3. Reshape to one row per county

dp05_file = raw_data_path / config["data_files"]["census_dp05"]
print(f"Loading {dp05_file}...")

dp05 = pd.read_csv(dp05_file, encoding="utf-8-sig", low_memory=False)
# encoding="utf-8-sig" handles the BOM (Byte Order Mark) that Census
# files sometimes include at the start.

print(f"Loaded: {dp05.shape[0]} rows x {dp05.shape[1]} columns")
print(f"(Rows = variables, Columns ~= counties x 4 + 1 label column)")

# --- Identify county names from column headers ---
# Columns look like: "Anderson County, Texas!!Estimate"
# We extract the county name by splitting on "!!"
label_col = dp05.columns[0]  # "Label (Grouping)"

# Get unique county names
county_cols = [c for c in dp05.columns if "!!Estimate" in c]
county_names = [c.split("!!")[0] for c in county_cols]
print(f"Found {len(county_names)} counties in DP05")

# --- Identify target rows by their label ---
# The Label column has hierarchical labels with leading whitespace indicating depth.
# We need to find specific rows. Let's clean the labels first.
dp05["label_clean"] = dp05[label_col].astype(str).str.strip()
# .str.strip() removes the leading/trailing whitespace (the indentation markers)

# Print all unique labels to find our targets
print("\nSearching for target variables in DP05...")

# Define the rows we want to extract
# For each target, we specify:
#   - search_text: text to match in the label column
#   - new_name: what to call this variable
#   - value_type: "estimate" for counts, "percent" for percentages

targets = [
    {"search": "Total population", "name": "total_population", "type": "estimate", "exact": True},
    {"search": "Median age (years)", "name": "median_age", "type": "estimate", "exact": True},
    {"search": "Hispanic or Latino (of any race)", "name": "pct_hispanic", "type": "percent", "exact": True},
]

# Find the row indices for our targets
target_rows = {}
for target in targets:
    search = target["search"]
    matches = dp05[dp05["label_clean"] == search]
    if len(matches) == 0:
        # Try partial match
        matches = dp05[dp05["label_clean"].str.contains(search, na=False, regex=False)]

    if len(matches) > 0:
        # Use the first match
        target_rows[target["name"]] = {
            "idx": matches.index[0],
            "type": target["type"],
            "label": matches.iloc[0]["label_clean"]
        }
        print(f"  Found '{target['name']}' at row {matches.index[0]}: '{matches.iloc[0]['label_clean']}'")
    else:
        print(f"  WARNING: Could not find '{search}' in DP05 labels")

# --- Extract values for each county ---
dp05_data = []
for county_name in county_names:
    row_data = {"county_name_dp05": county_name}

    for var_name, info in target_rows.items():
        idx = info["idx"]
        val_type = info["type"]

        # Build the column name
        if val_type == "estimate":
            col_name = f"{county_name}!!Estimate"
        else:  # percent
            col_name = f"{county_name}!!Percent"

        if col_name in dp05.columns:
            raw_val = dp05.loc[idx, col_name]
            # Clean and convert
            val_str = str(raw_val).replace(",", "").replace("(X)", "").replace("*****", "").replace("%", "").strip()
            try:
                row_data[var_name] = float(val_str)
            except (ValueError, TypeError):
                row_data[var_name] = np.nan
        else:
            row_data[var_name] = np.nan

    dp05_data.append(row_data)

dp05_df = pd.DataFrame(dp05_data)
print(f"\nExtracted DP05 data: {dp05_df.shape[0]} counties x {dp05_df.shape[1]} columns")

# --- Map DP05 county names to FIPS codes ---
# DP03 has both county_name and county_fips. We use it as the lookup.
# DP05 county names: "Anderson County, Texas"
# DP03 county names: "Anderson County, Texas"

# Create a name-to-FIPS lookup from DP03
name_to_fips = dict(zip(dp03_selected["county_name"], dp03_selected["county_fips"]))

# Match DP05 county names to FIPS
dp05_df["county_fips"] = dp05_df["county_name_dp05"].map(name_to_fips)

matched = dp05_df["county_fips"].notna().sum()
unmatched = dp05_df["county_fips"].isna().sum()
print(f"FIPS matching: {matched} matched, {unmatched} unmatched")

if unmatched > 0:
    unmatched_names = dp05_df[dp05_df["county_fips"].isna()]["county_name_dp05"].tolist()
    print(f"  Unmatched: {unmatched_names[:5]}...")

# Drop the temporary name column
dp05_df = dp05_df.drop(columns=["county_name_dp05"])

print("\nDP05 summary:")
for col in dp05_df.select_dtypes(include=[np.number]).columns:
    valid = dp05_df[col].notna().sum()
    print(f"  {col:25s}: {valid} valid values, "
          f"mean={dp05_df[col].mean():.1f}")

# =============================================================================
# STEP 3: MERGE DP03 AND DP05
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: MERGING DP03 AND DP05")
print("=" * 70)

# Inner join on county_fips: keep only counties present in BOTH datasets
census_merged = pd.merge(dp03_selected, dp05_df, on="county_fips", how="inner")
print(f"Merged dataset: {len(census_merged)} counties x {len(census_merged.columns)} columns")

# =============================================================================
# STEP 4: DATA QUALITY CHECKS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: DATA QUALITY")
print("=" * 70)

print("\nFinal columns and missing values:")
for col in census_merged.columns:
    n_missing = census_merged[col].isna().sum()
    pct = 100 * n_missing / len(census_merged)
    print(f"  {col:25s}: {n_missing:3d} missing ({pct:.1f}%)")

# Show sample data
print("\nSample data (first 5 counties):")
print(census_merged.head().to_string(index=False))

# =============================================================================
# STEP 5: SAVE
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: SAVING PROCESSED DATA")
print("=" * 70)

output_file = processed_data_path / "census_texas_county_2022.csv"
census_merged.to_csv(output_file, index=False)

file_size_kb = output_file.stat().st_size / 1024
print(f"Saved to: {output_file}")
print(f"File size: {file_size_kb:.1f} KB")
print(f"Final shape: {census_merged.shape[0]} rows x {census_merged.shape[1]} columns")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"Counties in final file: {len(census_merged)}")
print(f"")
print("Variables extracted:")
print(f"  From DP03 (Economic):")
print(f"    median_hh_income:  Median household income ($)")
print(f"    unemployment_pct:  Unemployment rate (%)")
print(f"    poverty_pct:       Families below poverty (%)")
print(f"    pct_insured:       Population with health insurance (%)")
print(f"  From DP05 (Demographic):")
print(f"    total_population:  Total county population")
print(f"    median_age:        Median age (years)")
print(f"    pct_hispanic:      Hispanic/Latino population (%)")
print(f"")
print(f"NEXT STEP: Run 04_process_usda.py")
print("=" * 70)
