"""
Stats for AI generated content
"""

import os
import pandas as pd
from sklearn.metrics import confusion_matrix
import argparse
import numpy as np
from scipy.stats import ttest_ind
import json
from pathlib import Path


def create_label(bn_folder, mm_folder):
    image_data = []
    for image in os.listdir(bn_folder):
        image_data.append({'Image': image, 'Label': 'Benign'})
        
    for image in os.listdir(mm_folder):
        image_data.append({'Image': image, 'Label': 'Melanoma'})
    
    df = pd.DataFrame(image_data)
    df = df.sort_values(by='Image')
    return df

def load_and_merge_results(res_paths):
    dfs = []
    """
    for path in res_paths:
        df = pd.read_csv(path)[['Image', 'Classification']]
        df['Image'] = df['Image'].astype(str).str.strip() + '.jpg'  # Append .jpg to all image names
        dfs.append(df)
    """
    dfs = [pd.read_csv(path)[['Image', 'Classification']] for path in res_paths]
    merged_df = dfs[0]
    for i, df in enumerate(dfs[1:], start=2):
        merged_df = merged_df.merge(df, on='Image', suffixes=(f'_run{i-1}', f'_run{i}'))
    merged_df.rename(columns={'Classification': f'Classification_run{len(dfs)}'}, inplace=True)
    return merged_df

def calculate_consensus(merged_df, reps):
    consensus_col = merged_df[[f'Classification_run{i}' for i in range(1, reps + 1)]].mode(axis=1)[0]
    merged_df['Consensus'] = consensus_col
    return merged_df

def calculate_metrics(true_labels, predicted_labels):
    tn, fp, fn, tp = confusion_matrix(true_labels, predicted_labels).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    specificity = tn / (tn + fp)
    sensitivity = tp / (tp + fn)
    return accuracy, specificity, sensitivity

def get_wrong_in_all_runs(merged_df, reps):
    wrong_in_all_runs = []
    for _, row in merged_df.iterrows():
        if all(row[f'Classification_run{i}'] == row['Classification_run1'] for i in range(2, reps + 1)):
            if row['Classification_run1'] != row['Label']:
                wrong_in_all_runs.append(row['Image'])
    return wrong_in_all_runs

def parse_args():
    parser = argparse.ArgumentParser(description="Result analysis")
    parser.add_argument('--k', type=int, default=0, help='Number of examples for few-shot learning')
    parser.add_argument('--knn', type=bool, default=False, help='Use knn to pick example or not. Default is False.')
    parser.add_argument('--reps', type=int, default=5, help='Total repetitions')
    parser.add_argument('--process', nargs='+', default=None, help='Process methods[query, examples], e.g., inpaint, crop. Pass multiple values separated by spaces.')
    parser.add_argument('--prompt_version', type=str, default='v3.0', help='Version of the text prompts used')
    parser.add_argument('--res_dir', type=str, default='./result', help='Folder of resuls')

    return parser.parse_args()

def main():
    args = parse_args()
    # Print settings to ensure everything is loaded correctly
    print(f"Number of Examples (k): {args.k}")
    print(f"Use KNN: {args.knn}" )
    print(f'Total reptitions: {args.reps}')
    print(f'Image preprocessing: {args.process}')
    print(f'Prompt version: {args.prompt_version}')
    print(f'Result directory: {args.prompt_version}')
    print(f'\n')
        
    k = args.k
    knn = args.knn
    reps = args.reps
    process = args.process
    prompt_version = args.prompt_version
    res_dir = args.res_dir
    print(f"res_dir {res_dir}")
    
    #=========================================
    # Task configuration
    if k == 0:
        task = f'{k}_shot_{prompt_version}{("_" + process[0] + "_" + process[1]) if process else ""}'
    else:
        task =  f'{k}_shot_{prompt_version}_{"KNN" if knn else "Random"}{("_" + process[0] + "_" + process[1]) if process else ""}'
    bn_dir = f'./data/bn_resized_label{("_" + process[0]) if process else ""}'
    mm_dir = f'./data/mm_resized_label{("_" + process[0]) if process else ""}'
    # bn_dir = './data/bn_test'
    # mm_dir = './data/mm_test'
    
    print(f"Task: {task}")
    res_paths = [os.path.join(res_dir, f'rep{i}', f'{task}.csv') for i in range(1, reps + 1)]
    print(f"res_paths  {res_paths}")
    print('------------------------------------')
    
    df = pd.read_csv(res_paths[0])
    print(df.head())

    merged_df = load_and_merge_results(res_paths)
    merged_df = calculate_consensus(merged_df, reps)

    gt_df = create_label(bn_dir, mm_dir)
    merged_df = merged_df.merge(gt_df, on='Image')  # Merge ground truth labels
    
    print(merged_df.head())

    # Accumulate metrics for each run
    accuracies, specificities, sensitivities = [], [], []
    binary_true_labels = [0 if label == 'Benign' else 1 for label in merged_df['Label'] if label != 'Unknown']
    
    for i in range(reps):
        binary_predicted_labels = [0 if label == 'Benign' else 1 for label, gt_label in zip(merged_df[f'Classification_run{i+1}'], merged_df['Label']) if gt_label != 'Unknown']
        accuracy, specificity, sensitivity = calculate_metrics(binary_true_labels, binary_predicted_labels)
        print(f'Run {i+1}:')
        print(f'Accuracy: {accuracy:.4f}')
        print(f'Specificity: {specificity:.4f}')
        print(f'Sensitivity: {sensitivity:.4f}')
        print('------------------------------------')
        
        accuracies.append(accuracy)
        specificities.append(specificity)
        sensitivities.append(sensitivity)

    # Calculate and print average metrics and standard deviation
    avg_accuracy, std_accuracy = np.mean(accuracies), np.std(accuracies)
    avg_specificity, std_specificity = np.mean(specificities), np.std(specificities)
    avg_sensitivity, std_sensitivity = np.mean(sensitivities), np.std(sensitivities)
    
    print('Average Metrics:')
    print(f'Accuracy: {avg_accuracy:.4f} +/- {std_accuracy:.4f}')
    print(f'Specificity: {avg_specificity:.4f} +/- {std_specificity:.4f}')
    print(f'Sensitivity: {avg_sensitivity:.4f} +/- {std_sensitivity:.4f}')
    print('------------------------------------')

    binary_predicted_labels_consensus = [0 if label == 'Benign' else 1 for label, gt_label in zip(merged_df['Consensus'], merged_df['Label']) if gt_label != 'Unknown']
    accuracy, specificity, sensitivity = calculate_metrics(binary_true_labels, binary_predicted_labels_consensus)
    print('Consensus:')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Specificity: {specificity:.4f}')
    print(f'Sensitivity: {sensitivity:.4f}')
    print('------------------------------------')

    wrong_in_all_runs = get_wrong_in_all_runs(merged_df[merged_df['Label'] != 'Unknown'], reps)
    print('Images wrong in all runs:', wrong_in_all_runs)
    # Save summary as CSV
    summary_df = pd.DataFrame({
        "Model": [os.path.basename(os.path.dirname(res_dir))],  # folder name = model name
        "Task": [task],
        "Accuracy": [avg_accuracy],
        "Accuracy_std": [std_accuracy],
        "Specificity": [avg_specificity],
        "Specificity_std": [std_specificity],
        "Sensitivity": [avg_sensitivity],
        "Sensitivity_std": [std_sensitivity],
        "Consensus_Accuracy": [accuracy],
        "Consensus_Specificity": [specificity],
        "Consensus_Sensitivity": [sensitivity],
        "Accuracy_reps": [accuracies],
        "Specificity_reps": [specificities],
        "Sensitivity_reps": [sensitivities]
    })
    
    
    summary_path = os.path.join(res_dir, f"{task}_summary.csv")
    
    # ------------ T-TEST vs GPT-4 Turbo ------------
    # Shared location (per k) to store/load Turbo replicates, e.g.
    # .../result_prompt_2.3_all_for_reviewers_ttest/k_is_0/turbo_reps_k0_v2.3.json
    res_path = Path(res_dir)
    k_folder = res_path.parents[1]       # .../k_is_<k>
    turbo_cache = k_folder / f"turbo_reps_k{k}_{prompt_version}.json"

    model_name = os.path.basename(os.path.dirname(res_dir))  # folder name = model
    is_turbo = (model_name == "gpt-4-turbo-2024-04-09")

    # Save Turbo replicates once so other models can load them
    if is_turbo:
        turbo_payload = {
            "Accuracy_reps": accuracies,
            "Specificity_reps": specificities,
            "Sensitivity_reps": sensitivities
        }
        turbo_cache.write_text(json.dumps(turbo_payload))
        # For Turbo itself, no p-values (baseline)
        summary_df["TTest_Accuracy_p"] = [None]
        summary_df["TTest_Specificity_p"] = [None]
        summary_df["TTest_Sensitivity_p"] = [None]
    else:
        # Try to load Turbo replicates
        if turbo_cache.exists():
            turbo = json.loads(turbo_cache.read_text())
            turbo_acc = turbo.get("Accuracy_reps", [])
            turbo_spec = turbo.get("Specificity_reps", [])
            turbo_sens = turbo.get("Sensitivity_reps", [])

            # Only run tests if both sides have replicates
            if len(turbo_acc) >= 2 and len(accuracies) >= 2:
                _, p_acc = ttest_ind(turbo_acc, accuracies, equal_var=False)
            else:
                p_acc = None

            if len(turbo_spec) >= 2 and len(specificities) >= 2:
                _, p_spec = ttest_ind(turbo_spec, specificities, equal_var=False)
            else:
                p_spec = None

            if len(turbo_sens) >= 2 and len(sensitivities) >= 2:
                _, p_sens = ttest_ind(turbo_sens, sensitivities, equal_var=False)
            else:
                p_sens = None

            summary_df["TTest_Accuracy_p"] = [p_acc]
            summary_df["TTest_Specificity_p"] = [p_spec]
            summary_df["TTest_Sensitivity_p"] = [p_sens]
        else:
            # Turbo hasn’t been processed yet
            summary_df["TTest_Accuracy_p"] = [None]
            summary_df["TTest_Specificity_p"] = [None]
            summary_df["TTest_Sensitivity_p"] = [None]

    
    
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()