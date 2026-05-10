import os
import json
import pandas as pd
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================

RESPONSES_DIR = "responses"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

METRICS = [
    "accuracy",
    "diversity",
    "novelty",
    "serendipity"
]

# ============================================================
# LOAD RESPONSES
# ============================================================

all_rows = []
pref_counts = {
    "baseline": 0,
    "proposed": 0,
    "same": 0
}

files = [f for f in os.listdir(RESPONSES_DIR) if f.endswith(".json")]

print(f"Found {len(files)} response files")

for filename in files:

    path = os.path.join(RESPONSES_DIR, filename)

    with open(path, "r") as f:
        data = json.load(f)

    pid = data.get("pid", filename)

    rounds = data.get("rounds", {})

    for round_name, round_data in rounds.items():

        # ====================================================
        # RECOVER ORIGINAL SYSTEMS
        # ====================================================

        # ASSUMPTION:
        # setA = proposed
        # setB = baseline

        proposed = round_data.get("setA_ratings", {})
        baseline = round_data.get("setB_ratings", {})

        row = {
            "participant": pid,
            "round": round_name
        }

        for metric in METRICS:

            row[f"baseline_{metric}"] = baseline.get(metric)
            row[f"proposed_{metric}"] = proposed.get(metric)

        all_rows.append(row)

        # ====================================================
        # PREFERENCES
        # ====================================================

        pref = round_data.get("pref_original", "")

        if "Set A" in pref:
            pref_counts["proposed"] += 1

        elif "Set B" in pref:
            pref_counts["baseline"] += 1

        else:
            pref_counts["same"] += 1

# ============================================================
# DATAFRAME
# ============================================================

if len(all_rows) == 0:
    raise ValueError("No response data found")


df = pd.DataFrame(all_rows)

print("\nLoaded rows:", len(df))

# Save raw merged data
raw_csv = os.path.join(RESULTS_DIR, "merged_results.csv")
df.to_csv(raw_csv, index=False)

print(f"Saved merged CSV -> {raw_csv}")

# ============================================================
# COMPUTE SUMMARY STATS
# ============================================================

summary_rows = []

for metric in METRICS:

    baseline_vals = df[f"baseline_{metric}"].dropna()
    proposed_vals = df[f"proposed_{metric}"].dropna()

    baseline_mean = baseline_vals.mean()
    proposed_mean = proposed_vals.mean()

    baseline_std = baseline_vals.std()
    proposed_std = proposed_vals.std()

    # ========================================================
    # STATISTICAL TESTS
    # ========================================================

    try:
        t_stat, t_p = ttest_rel(proposed_vals, baseline_vals)
    except:
        t_p = np.nan

    try:
        w_stat, w_p = wilcoxon(proposed_vals, baseline_vals)
    except:
        w_p = np.nan

    summary_rows.append({
        "metric": metric,
        "baseline_mean": round(baseline_mean, 3),
        "baseline_std": round(baseline_std, 3),
        "proposed_mean": round(proposed_mean, 3),
        "proposed_std": round(proposed_std, 3),
        "improvement": round(proposed_mean - baseline_mean, 3),
        "paired_ttest_p": round(t_p, 6),
        "wilcoxon_p": round(w_p, 6)
    })

summary_df = pd.DataFrame(summary_rows)

summary_csv = os.path.join(RESULTS_DIR, "summary_statistics.csv")
summary_df.to_csv(summary_csv, index=False)

print(f"Saved summary statistics -> {summary_csv}")

# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n================ SUMMARY ================")
print(summary_df)

# ============================================================
# PREFERENCE ANALYSIS
# ============================================================

pref_total = sum(pref_counts.values())

pref_df = pd.DataFrame([
    {
        "category": "Proposed preferred",
        "count": pref_counts["proposed"],
        "percentage": round(100 * pref_counts["proposed"] / pref_total, 2)
    },
    {
        "category": "Baseline preferred",
        "count": pref_counts["baseline"],
        "percentage": round(100 * pref_counts["baseline"] / pref_total, 2)
    },
    {
        "category": "About the same",
        "count": pref_counts["same"],
        "percentage": round(100 * pref_counts["same"] / pref_total, 2)
    }
])

pref_csv = os.path.join(RESULTS_DIR, "preferences.csv")
pref_df.to_csv(pref_csv, index=False)

print("\n================ PREFERENCES ================")
print(pref_df)

# ============================================================
# BAR PLOT
# ============================================================

x = np.arange(len(METRICS))
width = 0.35

baseline_means = [summary_df.loc[summary_df.metric == m, "baseline_mean"].values[0] for m in METRICS]
proposed_means = [summary_df.loc[summary_df.metric == m, "proposed_mean"].values[0] for m in METRICS]

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(x - width/2, baseline_means, width, label='Baseline')
ax.bar(x + width/2, proposed_means, width, label='Proposed')

ax.set_ylabel('Average Rating')
ax.set_title('Baseline vs Proposed System')
ax.set_xticks(x)
ax.set_xticklabels([m.capitalize() for m in METRICS])
ax.legend()

plot_path = os.path.join(RESULTS_DIR, "comparison_plot.png")

plt.tight_layout()
plt.savefig(plot_path, dpi=300)

print(f"Saved plot -> {plot_path}")

# ============================================================
# GENERATE TEXT REPORT
# ============================================================

report_path = os.path.join(RESULTS_DIR, "report.txt")

with open(report_path, "w") as f:

    f.write("ARTREF USER STUDY REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Participants: {len(files)}\n")
    f.write(f"Total evaluations: {len(df)}\n\n")

    f.write("SUMMARY STATISTICS\n")
    f.write("-" * 30 + "\n")

    for _, row in summary_df.iterrows():

        f.write(f"\nMetric: {row['metric']}\n")
        f.write(f"Baseline Mean : {row['baseline_mean']}\n")
        f.write(f"Proposed Mean : {row['proposed_mean']}\n")
        f.write(f"Improvement   : {row['improvement']}\n")
        f.write(f"Paired t-test p-value : {row['paired_ttest_p']}\n")
        f.write(f"Wilcoxon p-value      : {row['wilcoxon_p']}\n")

    f.write("\n\nPREFERENCE ANALYSIS\n")
    f.write("-" * 30 + "\n")

    for _, row in pref_df.iterrows():
        f.write(f"{row['category']}: {row['percentage']}%\n")

print(f"Saved report -> {report_path}")


