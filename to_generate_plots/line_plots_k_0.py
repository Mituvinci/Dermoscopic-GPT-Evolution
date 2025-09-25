# line_plots_k_0_reviewers.py
import argparse
import os
import math
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['pdf.fonttype'] = 42   # don’t convert text to paths

COLORS = {
    "Accuracy": "black",
    "Consensus_Accuracy": "black",
    "Specificity": "green",
    "Consensus_Specificity": "green",
    "Sensitivity": "orange",
    "Consensus_Sensitivity": "orange",
}

# map metric -> p-value column name in the CSV (Welch t-test vs Turbo)
TTEST_COLS = {
    "Accuracy": "TTest_Accuracy_p",
    "Specificity": "TTest_Specificity_p",
    "Sensitivity": "TTest_Sensitivity_p",
    # if you ever compute consensus p-values, add them here
}

MODEL_ORDER = [
    "gpt-4-turbo-2024-04-09",
    "gpt-4o-mini-2024-07-18",
    "gpt-4o-2024-08-06",
    "chatgpt-4o-latest",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-2025-04-14",
    "o3-2025-04-16",
    "gpt-5-mini-2025-08-07",
    "gpt-5-2025-08-07",
]

def pct_to_float(series):
    """Allow '65.5%' or numeric; return float 65.5, NaNs coerced."""
    return pd.to_numeric(series.astype(str).str.rstrip('%'), errors="coerce")

def stars_for_p(p, p05=0.05, p01=0.01, p001=0.001):
    if p is None or (isinstance(p, float) and (math.isnan(p) or p >= p05)):
        return ""

    return "*"

def annotate_stars(ax, x_positions, y_values, pvals, color, y_offset=2.0):
    """
    Place significance stars slightly above the data points.
    x_positions: list of x tick locations (0..N-1)
    y_values: values for the metric (floats)
    pvals: list of p-values aligned with x
    color: star color (match metric color)
    """
    for xi, yi, pv in zip(x_positions, y_values, pvals):
        s = stars_for_p(pv)
        if not s:
            continue
        # small vertical offset so stars don't overlap markers/errorbars
        ax.text(
            xi, yi + y_offset, s,
            color=color, fontsize=12, fontweight="bold",
            ha="center", va="bottom"
        )

def main(csv_path: str, mode: str, p05: float, p01: float, p001: float):
    df = pd.read_csv(csv_path)

    # keep only listed models and sort in fixed order
    df = df[df["Model"].isin(MODEL_ORDER)].copy()
    df["Model"] = pd.Categorical(df["Model"], categories=MODEL_ORDER, ordered=True)
    df.sort_values("Model", inplace=True)

    # infer k from first row (expects like '0_shot_v2.3' or '5_shot_v2.3_Random')
    k_value = str(df.get('k', '').iloc[0]).split("_")[0] if 'k' in df.columns else "?"

    # choose plotted columns
    if mode.lower() == "consensus":
        percentage_cols = ["Consensus_Accuracy", "Consensus_Specificity", "Consensus_Sensitivity"]
        std_cols = {}  # none for consensus
        title = "Consensus metrics per model"
        suffix = "consensus"
        use_errorbars = False
    elif mode.lower() == "average":
        percentage_cols = ["Accuracy", "Specificity", "Sensitivity"]
        std_cols = {"Accuracy": "Accuracy_std", "Specificity": "Specificity_std", "Sensitivity": "Sensitivity_std"}
        title = "Average metrics per model (with error bars)"
        suffix = "average"
        use_errorbars = True
    else:
        raise ValueError("mode must be 'consensus' or 'average'")

    # clean % strings
    for col in percentage_cols:
        df[col] = pct_to_float(df[col])
    for col in std_cols.values():
        df[col] = pct_to_float(df[col])

    # x positions and labels
    x_labels = df["Model"].tolist()
    x_positions = list(range(len(x_labels)))

    fig, ax = plt.subplots(figsize=(10, 6))

    # plot
    if use_errorbars:
        for col in percentage_cols:
            y = df[col].to_numpy()
            yerr = df[std_cols[col]].to_numpy()
            ax.errorbar(x_positions, y, yerr=yerr, label=col, marker="o", capsize=3,
                        color=COLORS[col], ecolor=COLORS[col], linewidth=1.8)
    else:
        for col in percentage_cols:
            ax.plot(x_positions, df[col].to_numpy(), marker="o", label=col, color=COLORS[col], linewidth=1.8)

    # annotate stars for t-tests (only for non-Turbo rows)
    for metric in percentage_cols:
        pcol = TTEST_COLS.get(metric.replace("Consensus_", ""), None)  # consensus uses same p-cols if you ever add them
        if pcol and pcol in df.columns:
            # set p for Turbo to None so no star is drawn at index 0
            pvals = df[pcol].tolist()
            # convert strings like "0.034" to float; leave Nones as None
            pvals = [float(p) if pd.notna(p) else None for p in pvals]
            # For safety, blank out Turbo p-value if present
            if x_labels and x_labels[0] == "gpt-4-turbo-2024-04-09":
                if len(pvals) > 0:
                    pvals[0] = None
            y_vals = df[metric].tolist()
            annotate_stars(ax, x_positions, y_vals, pvals, COLORS[metric], y_offset=2.0)

    # axes formatting
    ax.set_ylabel("%")
    ax.set_ylim(0, 100)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_title(f"Baseline performance (k={k_value})" if mode.lower()=="average" and k_value!="?" else title)

    # grid styling like your example
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.grid(axis="y", which="major", linestyle="-", linewidth=2, alpha=1)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticks(range(0, 101, 10), minor=True)
    ax.grid(axis="y", which="minor", linestyle="--", linewidth=2, alpha=1)

    ax.legend(frameon=True)

    # save
    out_dir = os.path.dirname(csv_path)
    out_path = os.path.join(out_dir, f"ISIC_prime_plot_{suffix}_k{k_value}_with_stars.pdf")
    plt.savefig(out_path, bbox_inches="tight", transparent=True)
    print(f"Saved plot to: {out_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot metrics and annotate significance vs GPT-4 Turbo.")
    parser.add_argument("--csv", required=True, help="Path to summary CSV")
    parser.add_argument("--mode", choices=["consensus", "average"], required=True)
    parser.add_argument("--p05", type=float, default=0.05, help="p-value threshold for *")
    parser.add_argument("--p01", type=float, default=0.01, help="p-value threshold for **")
    parser.add_argument("--p001", type=float, default=0.001, help="p-value threshold for ***")
    args = parser.parse_args()
    main(args.csv, args.mode, args.p05, args.p01, args.p001)
