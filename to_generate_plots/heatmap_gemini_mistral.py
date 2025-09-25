import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

csv_path = r"D:\Halima's Data\GPT\Dermatogy_project\heatmap_gemini_mistral.csv"

# Load the data
df = pd.read_csv(csv_path)

# --- READ CSV + EXTRACT k FROM "Task" (not "k") ---
df = pd.read_csv(csv_path)

# k is the first digit in strings like "0_shot_v2.3", "7_shot_v2.3_Random"
df['k_val'] = df['Task'].str.extract(r'^(\d)').astype(int)

# --- METRICS: parse numbers; auto-convert to % if values are 0–1 ---
metrics = ['Sensitivity', 'Specificity', 'Accuracy']
for m in metrics:
    df[m] = pd.to_numeric(df[m], errors='coerce')
    if df[m].max() <= 1.0:     # if given as fraction, convert to %
        df[m] *= 100.0

# --- MODEL ORDER: include Gemini/Mistral; reindex (no KeyError if some missing) ---
desired_order = [
    'gemini-2.5-flash', 'gemini-2.5-pro', 'mistral-small-latest'
    
]

fig, axes = plt.subplots(1, 3, figsize=(24, 6), constrained_layout=True)

for i, (ax, metric) in enumerate(zip(axes, metrics)):
    pivot_df = df.pivot(index='Model', columns='k_val', values=metric)

    # keep a fixed K grid even if some models miss 5 or 7 (cells become NaN)
    k_cols = [0, 1, 3, 5, 7]
    pivot_df = pivot_df.reindex(index=desired_order, columns=k_cols)
    print(metric)
    print(pivot_df)
    # plot; mask NaNs so missing K cells render blank
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        ax=ax,
        cbar=True,
        cbar_kws={'orientation': 'horizontal', 'label': f'{metric} (%)'},
        mask=pivot_df.isna()
    )

    ax.set_title(metric, fontsize=14)
    ax.set_xlabel('K =', fontsize=12)
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()

    if i != 0:
        ax.set_ylabel("")
        ax.set_yticks([])
    else:
        ax.set_ylabel('Model', fontsize=12)
output_path = r"D:\Halima's Data\GPT\Dermatogy_project\avg_acc_heatmap_gemini_mistral_cell.png"
plt.savefig(output_path, dpi=300)
plt.close()
