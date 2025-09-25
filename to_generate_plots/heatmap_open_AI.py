import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Load the CSV file
csv_path = r"D:\Halima's Data\GPT\Dermatogy_project\heatmap_input.csv"
df = pd.read_csv(csv_path)

# Extract numeric k value
df['k_val'] = df['k'].str.extract(r'(\d)').astype(int)

# Target metrics
metrics = ['Sensitivity', 'Specificity', 'Accuracy']
#metrics = ['Consensus_Sensitivity' ,'Consensus_Specificity', 'Consensus_Accuracy','delta']
for metric in metrics:
    df[metric] = df[metric].str.rstrip('%').astype(float)

# Define model order
desired_order = [
    'gpt-4-turbo-2024-04-09',
    'gpt-4o-mini-2024-07-18',
    'gpt-4o-2024-08-06',
    'chatgpt-4o-latest',
    'gpt-4.1-mini-2025-04-14',
    'gpt-4.1-2025-04-14',
    'o3-2025-04-16',
    'gpt-5-mini-2025-08-07',
    'gpt-5-2025-08-07'

]

# Plot setup
fig, axes = plt.subplots(1, 4, figsize=(24, 6), constrained_layout=True)

for i, (ax, metric) in enumerate(zip(axes, metrics)):
    pivot_df = df.pivot(index='Model', columns='k_val', values=metric)
    pivot_df = pivot_df.loc[desired_order].sort_index(axis=1)
    print(metric)
    print(pivot_df)

    # Plot heatmap with colorbar below
    sns.heatmap(
        pivot_df,
        annot=False,
        fmt=".1f",
        cmap="YlGnBu",
        ax=ax,
        cbar=True,
        cbar_kws={'orientation': 'horizontal', 'label': f'{metric} (%)'}
    )

    ax.set_title(metric, fontsize=14)
    ax.set_xlabel('K =', fontsize=12)
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()

    if i != 0:
        ax.set_ylabel("")
        ax.set_yticks([])  # Hide model names
    else:
        ax.set_ylabel('Model', fontsize=12)



# Save the figure
output_path = r"D:\Halima's Data\GPT\Dermatogy_project\avg_acc_heatmap_clean_layout_no_cell_value_811.png"
plt.savefig(output_path, dpi=300)
plt.close()

#print(f"Saved updated figure to:\n{output_path}")
