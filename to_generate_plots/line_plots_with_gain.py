# line_plots_with_gain_reviewers.py
import argparse
import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42   # don’t convert text to paths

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

COLORS = {
    "Accuracy": "black",
    "Specificity": "green",
    "Sensitivity": "orange",
}

# p-value columns expected in the *target* CSV (Welch t-test vs Turbo)
TTEST_COLS = {
    "Accuracy": "TTest_Accuracy_p",
    "Specificity": "TTest_Specificity_p",
    "Sensitivity": "TTest_Sensitivity_p",
}

def pct_to_float(series: pd.Series) -> pd.Series:
    """Works whether values have '%' or are already numeric."""
    return pd.to_numeric(series.astype(str).str.rstrip('%'), errors="coerce")

def stars_for_p(p, p05=0.05, p01=0.01, p001=0.001):
    if p is None or (isinstance(p, float) and (math.isnan(p) or p >= p05)):
        return ""

    return "*"

def annotate_stars(ax, x_positions, y_values, pvals, color, y_offset=2.0):
    """Place significance stars slightly above data points."""
    for xi, yi, pv in zip(x_positions, y_values, pvals):
        s = stars_for_p(pv)
        if not s:
            continue
        ax.text(xi, yi + y_offset, s, color=color, fontsize=12, fontweight="bold",
                ha="center", va="bottom")

def prep_df(path: str, mode: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # keep only our ordered models
    df = df[df["Model"].isin(MODEL_ORDER)].copy()
    df["Model"] = pd.Categorical(df["Model"], categories=MODEL_ORDER, ordered=True)
    df.sort_values("Model", inplace=True)

    if mode == "consensus":
        cols = ["Consensus_Accuracy", "Consensus_Specificity", "Consensus_Sensitivity"]
        std_map = {}
    else:
        cols = ["Accuracy", "Specificity", "Sensitivity"]
        std_map = {"Accuracy": "Accuracy_std", "Specificity": "Specificity_std", "Sensitivity": "Sensitivity_std"}

    for c in cols:
        if c in df.columns:
            df[c] = pct_to_float(df[c])
    for c in std_map.values():
        if c in df.columns:
            df[c] = pct_to_float(df[c])
    return df

def main(csv_base: str, csv_target: str, mode: str, out: str | None,
         p05: float, p01: float, p001: float):
    mode = mode.lower()
    if mode not in {"consensus", "average"}:
        raise ValueError("mode must be 'consensus' or 'average'")

    base = prep_df(csv_base, mode)
    tgt  = prep_df(csv_target, mode)

    # figure out k values (for filename/labels only)
    def extract_k(df: pd.DataFrame) -> str:
        if "k" in df.columns and pd.notna(df["k"].iloc[0]):
            return str(df["k"].iloc[0]).split("_")[0]
        return "?"

    k_base = extract_k(base)
    k_tgt  = extract_k(tgt)

    # pick proper metric column names
    if mode == "consensus":
        acc_col, spe_col, sen_col = "Consensus_Accuracy", "Consensus_Specificity", "Consensus_Sensitivity"
        std_map = {}
        use_errorbars = False
        title_left = f"Consensus metrics per model (k={k_tgt})"
        suffix = "consensus"
    else:
        acc_col, spe_col, sen_col = "Accuracy", "Specificity", "Sensitivity"
        std_map = {"Accuracy": "Accuracy_std", "Specificity": "Specificity_std", "Sensitivity": "Sensitivity_std"}
        use_errorbars = all(c in tgt.columns for c in std_map.values())
        title_left = f"Average metrics per model (k={k_tgt})"
        suffix = "average"

    # align rows by Model (baseline vs target) for gain
    merged = tgt[["Model", acc_col]].merge(
        base[["Model", acc_col]].rename(columns={acc_col: "Baseline_Accuracy"}),
        on="Model", how="inner"
    )

    # compute gain in percentage points
    gain_pp = merged[acc_col].values - merged["Baseline_Accuracy"].values

    # propagate error if available (RSS, independence assumption)
    gain_err = None
    if use_errorbars and std_map.get("Accuracy") in tgt.columns and std_map.get("Accuracy") in base.columns:
        acc_std_t = pct_to_float(tgt[std_map["Accuracy"]])
        acc_std_b = pct_to_float(base[std_map["Accuracy"]])
        tmp = pd.concat(
            [tgt[["Model", std_map["Accuracy"]]].rename(columns={std_map["Accuracy"]: "t_std"}),
             base[["Model", std_map["Accuracy"]]].rename(columns={std_map["Accuracy"]: "b_std"})],
            axis=1
        )
        tmp = tmp.loc[:, ~tmp.columns.duplicated()]
        tmp = tmp.dropna()
        tmp = tmp.set_index("Model").reindex(merged["Model"]).reset_index()
        gain_err = np.sqrt(pct_to_float(tmp["t_std"]).values**2 + pct_to_float(tmp["b_std"]).values**2)

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(tgt["Model"]))
    x_labels = tgt["Model"].tolist()
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=45, ha="right")

    # Left axis: target k metrics
    if use_errorbars:
        ax.errorbar(x, tgt[acc_col].values, yerr=tgt[std_map["Accuracy"]].values,
                    marker="o", color="black", capsize=3, label=f"{acc_col} (k={k_tgt})")
        ax.errorbar(x, tgt[spe_col].values, yerr=tgt[std_map["Specificity"]].values,
                    marker="o", color="green", capsize=3, label=f"{spe_col} (k={k_tgt})")
        ax.errorbar(x, tgt[sen_col].values, yerr=tgt[std_map["Sensitivity"]].values,
                    marker="o", color="orange", capsize=3, label=f"{sen_col} (k={k_tgt})")
    else:
        ax.plot(x, tgt[acc_col].values, marker="o", color="black",  label=f"{acc_col} (k={k_tgt})")
        ax.plot(x, tgt[spe_col].values, marker="o", color="green",  label=f"{spe_col} (k={k_tgt})")
        ax.plot(x, tgt[sen_col].values, marker="o", color="orange", label=f"{sen_col} (k={k_tgt})")

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)
    ax.set_title(title_left)

    # Aesthetics
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.grid(axis="y", which="major", linestyle="-", linewidth=2, alpha=1)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticks(range(0, 101, 10), minor=True)
    ax.grid(axis="y", which="minor", linestyle="--", linewidth=2, alpha=1)

    # ---- Significance stars on the target k curves (vs Turbo) ----
    # Use p-values from the *target* CSV. No star for Turbo itself.
    if all(col in tgt.columns for col in TTEST_COLS.values()):
        # blank Turbo p for safety
        def pvec(col):
            v = tgt[col].tolist()
            v = [float(p) if pd.notna(p) else None for p in v]
            if x_labels and x_labels[0] == "gpt-4-turbo-2024-04-09":
                v[0] = None
            return v

        acc_p = pvec(TTEST_COLS["Accuracy"])
        spe_p = pvec(TTEST_COLS["Specificity"])
        sen_p = pvec(TTEST_COLS["Sensitivity"])

        annotate_stars(ax, x, tgt[acc_col].tolist(), acc_p, COLORS["Accuracy"], y_offset=2.0)
        annotate_stars(ax, x, tgt[spe_col].tolist(), spe_p, COLORS["Specificity"], y_offset=2.0)
        annotate_stars(ax, x, tgt[sen_col].tolist(), sen_p, COLORS["Sensitivity"], y_offset=2.0)
    else:
        print("(!) p-value columns not found in target CSV; no stars drawn.")

    # Right axis: gain vs baseline (pp)
    ax2 = ax.twinx()
    ax2.plot(x, gain_pp, linestyle="--", marker="D", label="Accuracy gain vs k=0 (pp)")
    ax2.axhline(0, linewidth=1, alpha=0.35)

    # fixed, inverted style like your earlier version
    ax2.set_autoscaley_on(False)
    ax2.set_ylim(0, 60)            # inverted visual scale
    ax2.set_yticks([60, 50, 40, 30, 20, 10, 0])
    ax2.set_yticks([55, 45, 35, 25, 15, 5], minor=True)
    ax2.set_ylabel("Accuracy gain vs k=0 (pp)")
    ax2.tick_params(axis='y')

    # Combined legend saved separately
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    handles = lines1 + lines2
    labels  = labels1 + labels2

    legend_out = (os.path.splitext(out)[0] + "_legend.pdf") if out else \
                 os.path.join(os.path.dirname(csv_target), f"legend_ISIC_prime_{suffix}_k{k_tgt}.pdf")
    fig_leg = plt.figure(figsize=(4, 1.2))
    fig_leg.legend(handles, labels, loc="center", frameon=False, ncol=1)
    fig_leg.savefig(legend_out, bbox_inches="tight", transparent=True)
    plt.close(fig_leg)

    # Save plot
    if out is None:
        out_dir = os.path.dirname(csv_target)
        out = os.path.join(out_dir, f"ISIC_prime_line_plot_{suffix}_k{k_tgt}_vs_k0_with_stars.pdf")
    ext = os.path.splitext(out)[1].lstrip('.').lower()
    plt.savefig(out, format=ext, bbox_inches='tight', transparent=True)
    print(f"Saved plot to: {out}")
    plt.show()

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Plot target-k metrics with secondary y-axis (gain vs k=0) and annotate significance vs GPT-4 Turbo."
    )
    p.add_argument("--csv_base", required=True, help="CSV for baseline (k=0)")
    p.add_argument("--csv_target", required=True, help="CSV for target k (>0)")
    p.add_argument("--mode", choices=["consensus", "average"], required=True, help="Which column set to use.")
    p.add_argument("--out", default=None, help="Optional output path (pdf/png/svg)")
    p.add_argument("--p05", type=float, default=0.05, help="p-value threshold for *")
    p.add_argument("--p01", type=float, default=0.01, help="p-value threshold for **")
    p.add_argument("--p001", type=float, default=0.001, help="p-value threshold for ***")
    args = p.parse_args()
    main(args.csv_base, args.csv_target, args.mode, args.out, args.p05, args.p01, args.p001)
