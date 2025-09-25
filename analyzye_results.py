import os
import pandas as pd
import time

start_time = time.time()

k_list = [0, 5]  # extend with 1,3 later when ready
prompt_version = "v2.3"

# Root where you want to read/write per-model results
ROOT = "./result_prompt_2.3_all_for_reviewers_ttest"

model_folders = [
    "gpt-4-turbo-2024-04-09",
    "chatgpt-4o-latest",
    "gpt-4.1-2025-04-14",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4o-2024-08-06",
    "gpt-4o-mini-2024-07-18",
    "o3-2025-04-16",
    "gpt-5-mini-2025-08-07",
    "gpt-5-2025-08-07",
]

rep = 5

# --- Run per-model analysis (Turbo first so it writes the turbo_reps cache) ---
for k in k_list:
    k_dir = f"k_is_{k}"
    for model in model_folders:
        if k == 0:
            res_dir = f"{ROOT}/{k_dir}/{model}/{k}_shot_{prompt_version}"
        else:
            res_dir = f"{ROOT}/{k_dir}/{model}/{k}_shot_{prompt_version}_Random"
        os.system(f"python result_analysis_devs_reviewers.py --k {k} --rep {rep} --res_dir {res_dir} --prompt_version {prompt_version}")

elapsed_time = time.time() - start_time
print(f"\nTotal time: {elapsed_time/60.0:.2f} minutes")

# --- Collect per-model summaries from the same ROOT we used above ---
summary_files = []
for k in k_list:
    k_dir = f"k_is_{k}"
    if k == 0:
        csv_name = f"{k}_shot_{prompt_version}_summary.csv"
        per_model_paths = [f"{ROOT}/{k_dir}/{m}/{k}_shot_{prompt_version}/{csv_name}" for m in model_folders]
    else:
        csv_name = f"{k}_shot_{prompt_version}_Random_summary.csv"
        per_model_paths = [f"{ROOT}/{k_dir}/{m}/{k}_shot_{prompt_version}_Random/{csv_name}" for m in model_folders]
    summary_files.extend(per_model_paths)

dfs = [pd.read_csv(p) for p in summary_files if os.path.exists(p)]
combined = pd.concat(dfs, ignore_index=True)

out_name = f"./combined_summaries_with_ttests_{'_'.join(map(str,k_list))}_{prompt_version}.csv"
combined.to_csv(out_name, index=False)
print("✔️ Combined summary saved to", out_name)
