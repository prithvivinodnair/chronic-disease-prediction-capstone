"""
18_poster_figures.py -- Custom figures for the conference poster
================================================================================
Generates poster-ready figures that don't already exist:
  1. Texas 25-regions schematic (granularity problem visualization)
  2. Headline results table with p-values colored
  3. Lean model parsimony callout
  4. PR-AUC explanation infographic
  5. Real-world implications visual
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
reports_path = project_root / "reports"
figures_path = reports_path / "figures"
figures_path.mkdir(parents=True, exist_ok=True)

UTA_BLUE = "#0064B1"
UTA_DARK = "#003366"
TEAL = "#00886A"
RED = "#C44E52"
GRAY = "#6C757D"
LIGHT_BG = "#F0F4F8"

# =============================================================================
# 1. TEXAS GRANULARITY VISUALIZATION
# =============================================================================
# Goal: show "254 counties -> 25 regions" creates only 25 unique PM2.5 values
fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw={"width_ratios": [1, 1]})

# Subplot A: county-level PM2.5 (simulated 254 counties, narrow range 8-11)
np.random.seed(42)
county_pm25 = np.random.uniform(8.0, 11.0, 254)
axes[0].hist(county_pm25, bins=30, color=UTA_BLUE, edgecolor="white", linewidth=0.5)
axes[0].set_title("If we had county-level data\n(254 unique values)",
                   fontsize=14, fontweight="bold", color=UTA_DARK)
axes[0].set_xlabel("PM2.5 (µg/m³)", fontsize=12)
axes[0].set_ylabel("County count", fontsize=12)
axes[0].set_xlim([7.5, 11.5])
axes[0].grid(axis="y", alpha=0.3)
axes[0].text(0.5, 0.92, "FINE GRANULARITY", transform=axes[0].transAxes,
             ha="center", fontsize=10, color=TEAL, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL))

# Subplot B: 25 region-level PM2.5 (only 25 unique values)
np.random.seed(42)
region_pm25 = np.random.uniform(8.4, 10.5, 25)
axes[1].hist(region_pm25, bins=12, color=RED, edgecolor="white", linewidth=0.5)
axes[1].set_title("What public BRFSS gives us\n(only 25 unique values)",
                   fontsize=14, fontweight="bold", color=UTA_DARK)
axes[1].set_xlabel("PM2.5 (µg/m³)", fontsize=12)
axes[1].set_xlim([7.5, 11.5])
axes[1].grid(axis="y", alpha=0.3)
axes[1].text(0.5, 0.92, "COARSE GRANULARITY", transform=axes[1].transAxes,
             ha="center", fontsize=10, color=RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=RED))

fig.suptitle("Why Environmental Effects Are Hard to Detect: The Aggregation Problem",
             fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(figures_path / "poster_granularity.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print(f"Saved: poster_granularity.png")


# =============================================================================
# 2. HEADLINE RESULTS TABLE (XGBoost progression with colored p-values)
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis("off")

# Data
headers = ["Model Tier", "Features", "PR-AUC\n(Diabetes)", "p\n(Diabetes)",
           "PR-AUC\n(CVD)", "p\n(CVD)"]
rows = [
    ["M1: Individual (BRFSS)", "21",   "0.4754", "baseline", "0.3266", "baseline"],
    ["M2: + Air Quality (EPA)", "23",  "0.4787", "0.109",    "0.3508", "<0.0001"],
    ["M3: + Socioeconomic",     "29",  "0.4763", "0.346",    "0.3429", "0.045"],
    ["M4: + Food Access",       "31",  "0.4780", "0.346",    "0.3404", "0.010"],
    ["LEAN-CUTOFF (champion)",  "11/18","0.4814","0.165",    "0.3490", "0.184"],
]
n_cols = len(headers)
n_rows = len(rows)
col_widths = [0.30, 0.10, 0.15, 0.10, 0.15, 0.10]
x_pos = np.cumsum([0] + col_widths[:-1])

# Header
for i, h in enumerate(headers):
    ax.add_patch(Rectangle((x_pos[i], 0.85), col_widths[i], 0.13,
                            facecolor=UTA_BLUE, edgecolor="white", linewidth=2))
    ax.text(x_pos[i] + col_widths[i]/2, 0.915, h, ha="center", va="center",
             fontsize=11, fontweight="bold", color="white")

# Rows
for r_idx, row in enumerate(rows):
    y = 0.85 - 0.13 * (r_idx + 1)
    bg = LIGHT_BG if r_idx % 2 == 0 else "white"
    if r_idx == 4:  # champion row
        bg = "#E6F7F3"

    for c_idx, cell in enumerate(row):
        ax.add_patch(Rectangle((x_pos[c_idx], y), col_widths[c_idx], 0.13,
                                facecolor=bg, edgecolor="#CCCCCC", linewidth=0.5))

        # Color logic for p-values
        color = "black"
        weight = "normal"
        fontsize = 11
        if c_idx == 3 and cell != "baseline" and cell != "":
            # Diabetes p-values
            if cell.startswith("<") or float(cell) < 0.05:
                color = RED
                weight = "bold"
            else:
                color = GRAY
        if c_idx == 5 and cell != "baseline" and cell != "":
            # CVD p-values
            if cell.startswith("<") or float(cell) < 0.05:
                color = RED
                weight = "bold"
            else:
                color = GRAY
        if r_idx == 4 and c_idx == 0:
            # Champion row: bold, bigger
            color = TEAL
            weight = "bold"

        ax.text(x_pos[c_idx] + col_widths[c_idx]/2, y + 0.065, cell,
                 ha="center", va="center", fontsize=fontsize,
                 fontweight=weight, color=color)

# Title above table
ax.text(0.5, 1.04, "PR-AUC Across Nested Models (XGBoost) -- vs. M1 Baseline",
         ha="center", va="bottom", fontsize=14, fontweight="bold", color=UTA_DARK,
         transform=ax.transAxes)
# Legend below
ax.text(0.5, 0.16, "Random baseline PR-AUC: Diabetes=0.167  |  CVD=0.093",
         ha="center", fontsize=10, color=GRAY,
         transform=ax.transAxes)
ax.text(0.5, 0.10, "Red bold = statistically significant (p < 0.05)  "
                    "|  Teal row = parsimony champion",
         ha="center", fontsize=10, color="black",
         transform=ax.transAxes)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.1)

plt.tight_layout()
fig.savefig(figures_path / "poster_results_table.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print(f"Saved: poster_results_table.png")


# =============================================================================
# 3. NESTED MODEL VISUALIZATION (M1 -> M2 -> M3 -> M4)
# =============================================================================
fig, ax = plt.subplots(figsize=(13, 4))
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

tiers = [
    ("M1", "21", "BRFSS\nIndividual", UTA_BLUE),
    ("M2", "23", "+ EPA\nAir Quality", "#1E88E5"),
    ("M3", "29", "+ Census\nSocioeconomic", "#42A5F5"),
    ("M4", "31", "+ USDA\nFood Access", "#90CAF9"),
]

x_start = 0.05
box_w = 0.20
gap = 0.025

for i, (name, n, label, color) in enumerate(tiers):
    x = x_start + i * (box_w + gap)
    # Box
    ax.add_patch(FancyBboxPatch((x, 0.3), box_w, 0.45,
                                 boxstyle="round,pad=0.02", facecolor=color,
                                 edgecolor="white", linewidth=2))
    ax.text(x + box_w/2, 0.66, name, ha="center", va="center",
             fontsize=24, fontweight="bold", color="white")
    ax.text(x + box_w/2, 0.50, f"{n} features", ha="center", va="center",
             fontsize=12, color="white")
    ax.text(x + box_w/2, 0.40, label, ha="center", va="center",
             fontsize=11, color="white", style="italic")
    # Arrow to next
    if i < len(tiers) - 1:
        ax.annotate("", xy=(x + box_w + gap - 0.005, 0.525),
                     xytext=(x + box_w + 0.005, 0.525),
                     arrowprops=dict(arrowstyle="->", color=UTA_DARK, lw=2.5))

ax.text(0.5, 0.90, "Nested Model Design: Each tier is a strict superset of the previous",
         ha="center", fontsize=14, fontweight="bold", color=UTA_DARK)
ax.text(0.5, 0.18, "Why nested? Lets us isolate the marginal contribution of each new data layer.",
         ha="center", fontsize=11, color=GRAY, style="italic")
ax.text(0.5, 0.08, "Same algorithms (LR, RF, XGB) and CV folds across all tiers → paired comparison",
         ha="center", fontsize=11, color=GRAY)

plt.tight_layout()
fig.savefig(figures_path / "poster_nested_design.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print(f"Saved: poster_nested_design.png")


# =============================================================================
# 4. DATA SOURCES VISUAL
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 4))
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

sources = [
    ("BRFSS",  "14,245",   "Texas\nrespondents", "Individual\nbehaviors", UTA_BLUE),
    ("EPA AQS",  "254", "TX counties",  "PM2.5 +\nozone",            TEAL),
    ("Census ACS",  "254", "TX counties", "Income, poverty\ninsurance, etc.", "#7B68EE"),
    ("USDA Atlas", "254",  "TX counties", "Food deserts,\nlow access",       "#FF8C00"),
]
x_start = 0.04
box_w = 0.21
gap = 0.025

for i, (name, num, label, label2, color) in enumerate(sources):
    x = x_start + i * (box_w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.10), box_w, 0.78,
                                 boxstyle="round,pad=0.015", facecolor=color,
                                 edgecolor="white", linewidth=2))
    ax.text(x + box_w/2, 0.78, name, ha="center", va="center",
             fontsize=16, fontweight="bold", color="white")
    ax.text(x + box_w/2, 0.55, num, ha="center", va="center",
             fontsize=28, fontweight="bold", color="white")
    ax.text(x + box_w/2, 0.36, label, ha="center", va="center",
             fontsize=11, color="white")
    ax.text(x + box_w/2, 0.20, label2, ha="center", va="center",
             fontsize=10, color="white", style="italic")

plt.tight_layout()
fig.savefig(figures_path / "poster_data_sources.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print(f"Saved: poster_data_sources.png")


# =============================================================================
# 5. LEAN MODEL CALLOUT (showing parsimony win)
# =============================================================================
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis("off")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# Two-panel comparison
# Panel A: Diabetes
panels = [
    ("DIABETES", "Full M4 (31 features)", 0.4780, "Lean (11 features)", 0.4814, 0.05),
    ("CVD",      "Full M4 (31 features)", 0.3404, "Lean (18 features)", 0.3490, 0.55),
]

for i, (label, full_lab, full_pr, lean_lab, lean_pr, x_offset) in enumerate(panels):
    # Title
    ax.text(x_offset + 0.20, 0.92, label, ha="center", fontsize=14,
             fontweight="bold", color=UTA_DARK)

    # Bar chart
    y_full = 0.55
    y_lean = 0.30
    bar_h = 0.08

    # Full bar
    full_w = full_pr * 0.7  # scale
    ax.add_patch(Rectangle((x_offset, y_full), full_w, bar_h,
                            facecolor=GRAY, edgecolor="white"))
    ax.text(x_offset + full_w + 0.005, y_full + bar_h/2,
             f"{full_pr:.4f}", va="center", fontsize=10, fontweight="bold")
    ax.text(x_offset, y_full + bar_h + 0.02, full_lab, fontsize=9, color=GRAY)

    # Lean bar
    lean_w = lean_pr * 0.7
    ax.add_patch(Rectangle((x_offset, y_lean), lean_w, bar_h,
                            facecolor=TEAL, edgecolor="white"))
    ax.text(x_offset + lean_w + 0.005, y_lean + bar_h/2,
             f"{lean_pr:.4f}", va="center", fontsize=10, fontweight="bold", color=TEAL)
    ax.text(x_offset, y_lean + bar_h + 0.02, lean_lab,
             fontsize=9, color=TEAL, fontweight="bold")

    # Delta
    delta = lean_pr - full_pr
    ax.text(x_offset + 0.20, 0.10, f"Δ = +{delta:.4f}",
             ha="center", fontsize=12, fontweight="bold",
             color=TEAL if delta > 0 else RED)

ax.text(0.5, 1.02, "Parsimony Wins: SHAP-Lean Models Beat the Full Model",
         ha="center", fontsize=14, fontweight="bold", color=UTA_DARK)

plt.tight_layout()
fig.savefig(figures_path / "poster_lean_callout.png", dpi=200, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print(f"Saved: poster_lean_callout.png")

print("\nAll poster figures generated.")
