# Chronic Disease Prediction Using Environmental Factors

> Does regional environmental data improve diabetes and cardiovascular disease prediction beyond individual factors?

**Data Science Capstone — Spring 2026**
**Group 2:** Prithvi Vinod Nair, Dasaradhi Boddu, Venkata Nagasai Sreeram Avasarala
**Faculty Advisor:** Dr. Rozsa Zaruba
**University of Texas at Arlington — College of Engineering**

---

## TL;DR

Standard chronic-disease risk models (Framingham, ASCVD, ADA Risk Test) use only individual-level inputs. We tested whether adding regional environmental data — air quality, socioeconomic context, food access — improves prediction.

Using **14,245 Texas BRFSS 2022 respondents** linked to county-level EPA, Census ACS, and USDA Food Atlas data, we built four nested models (M1 → M4) and evaluated three algorithms (Logistic Regression, Random Forest, XGBoost) under 5-fold stratified cross-validation, scored by **PR-AUC** (precision-recall AUC, appropriate for imbalanced classes — diabetes 16.7%, CVD 9.3%).

**Headline result:** Adding EPA air quality features (PM2.5 + ozone) significantly improved CVD prediction with XGBoost — **ΔPR-AUC = +0.025, p < 0.0001 (paired bootstrap, 5,000 resamples, 95% CI [+0.015, +0.037])**. No environmental layer improved diabetes prediction.

**Caveat:** Public BRFSS does not include county FIPS codes, so we could only link environmental data to 25 sampling regions. PM2.5 has only 25 unique values across the dataset. The +0.025 effect is therefore a **lower bound** on the true environmental contribution.

---

## Repository structure

```
capstone/
├── config/                      Configuration (config.yaml)
├── scripts/                     Numbered pipeline (01 → 18)
│   ├── 01_process_brfss.py      Ingest + filter Texas BRFSS 2022
│   ├── 02_process_epa.py        Ingest EPA AQS PM2.5 + ozone
│   ├── 03_process_census.py     Ingest Census ACS 2022
│   ├── 04_process_usda.py       Ingest USDA Food Atlas
│   ├── 05_merge_all.py          Merge to 25 BRFSS sampling regions
│   ├── 06_build_features.py     MICE-PMM imputation, alcohol correction
│   ├── 10_run_models_m1_prauc.py    M1 baseline (BRFSS only)
│   ├── 11_run_models_m2_prauc.py    M2 (M1 + EPA)
│   ├── 12_run_models_m3_prauc.py    M3 (M2 + Census)
│   ├── 13_run_models_m4_prauc.py    M4 (M3 + USDA)
│   ├── 14_shap_analysis.py          SHAP feature importance
│   ├── 15_shap_lean_models.py       SHAP-based feature selection
│   ├── 16_sensitivity_alcohol.py    Alcohol correction sensitivity
│   ├── 17_sensitivity_drop_alcohol.py   Drop-alcohol sensitivity
│   ├── 18_poster_figures.py         Custom figures for the conference poster
│   └── common/
│       └── modeling_utils.py        Shared helpers (build_xgb, paired_bootstrap_pr_auc, fit_score_fold, ...)
├── tests/
│   └── test_modeling_utils.py   25 unit tests for the load-bearing helpers
├── reports/
│   ├── *.csv                    All result tables
│   └── figures/                 PR curves, SHAP plots, progression charts
├── presentation/
│   ├── final_poster.pptx/.pdf   40 × 32 conference poster
│   ├── final_report.docx        5-page final report
│   ├── poster_session_prep.docx Q&A prep document
│   └── ...
├── data/
│   └── final/feature_sets.json  Canonical M1-M4 feature definitions
└── notebooks/                   (Reserved for exploratory work)
```

Note: raw data and intermediate CSVs are gitignored (the BRFSS XPT alone is ~1.2 GB). Re-download instructions are below.

---

## Reproducing the analysis

### 1. Install dependencies

```bash
python -m pip install pandas numpy scikit-learn xgboost optuna shap miceforest pyyaml matplotlib seaborn pytest
```

Tested on Python 3.13 with scikit-learn 1.5, XGBoost 2.x, optuna 4.x.

### 2. Download raw data

| Source          | Where                                                              | What to download                                                         |
| --------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| BRFSS 2022      | https://www.cdc.gov/brfss/annual_data/annual_2022.html             | `LLCP2022.XPT`                                                           |
| EPA AQS 2022    | https://aqs.epa.gov/aqsweb/airdata/download_files.html             | Annual `daily_88101_2022.zip` (PM2.5) and `daily_44201_2022.zip` (ozone) |
| Census ACS 2022 | https://data.census.gov                                            | DP03 (economic), DP05 (demographic) for Texas counties                   |
| USDA Food Atlas | https://www.ers.usda.gov/data-products/food-access-research-atlas/ | `Food Access Research Atlas.csv`                                         |

Place them in `data/raw/`.

### 3. Run the pipeline

```bash
# Data processing
python scripts/01_process_brfss.py
python scripts/02_process_epa.py
python scripts/03_process_census.py
python scripts/04_process_usda.py
python scripts/05_merge_all.py
python scripts/06_build_features.py

# Modeling (uses cached XGBoost hyperparameters from reports/best_hyperparameters.json)
python scripts/10_run_models_m1_prauc.py
python scripts/11_run_models_m2_prauc.py
python scripts/12_run_models_m3_prauc.py
python scripts/13_run_models_m4_prauc.py

# Interpretation + sensitivity
python scripts/14_shap_analysis.py
python scripts/15_shap_lean_models.py
python scripts/16_sensitivity_alcohol.py
python scripts/17_sensitivity_drop_alcohol.py

# Custom figures
python scripts/18_poster_figures.py
```

### 4. Run the tests

```bash
python -m pytest tests/ -v
```

Expected: 25 passed.

---

## Methodological notes

- **Class imbalance:** Diabetes 16.7% positive, CVD 9.3% positive. Handled via `class_weight='balanced'` (LR/RF) and `scale_pos_weight` (XGBoost).
- **Threshold selection:** F1-optimal (preferred over Youden's J for imbalanced classification).
- **Hyperparameter tuning:** Optuna (30 trials, 3-fold inner CV, PR-AUC objective, early stopping) — XGBoost only. Pilot tuning showed LR and RF were near-optimal at default settings.
- **Statistical comparison:** Paired bootstrap (5,000 resamples) on aggregated test predictions. DeLong's test does not extend to PR-AUC.
- **Imputation:** MICE-PMM for alcohol (1,870 missing) and BMI components (2,041 missing). Alcohol consumption multiplied by 1.5× for non-zero values to correct for documented under-reporting (Stockwell et al., 2004).
- **Geographic linkage:** All county-level environmental data aggregated to 25 BRFSS sampling regions using population-weighted means.

---

## Known limitations

1. **25-region geographic granularity.** Public BRFSS does not include county codes. The +0.025 EPA-CVD effect is a lower bound; finer geography would likely amplify it.
2. **Texas-only cohort.** Multi-state replication is needed before claiming geographic generalizability.
3. **Self-reported outcomes.** BRFSS uses "Has a doctor ever told you..." questions. Misclassification ~10-15% in published validation studies.
4. **Cross-sectional design.** Supports prediction, not causal inference.
5. **No external validation.** 5-fold CV is the only validation strategy; an external cohort (e.g., NHANES) is the natural next step.

---

## License

Code in this repository is shared for academic reproducibility. Source data are subject to their respective licenses (CDC BRFSS public-use, EPA AQS public, Census ACS public, USDA Food Atlas public).
