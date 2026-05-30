import ast
import pandas as pd
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from utils import *

def invert_face_order(face_list):

    if isinstance(face_list, str):
        face_list = ast.literal_eval(face_list)

    result = [None] * 4

    for order, face in enumerate(face_list, start=1):
        alt_num = int(face.replace("Face", ""))
        result[alt_num - 1] = order

    return result

def sort_scores_and_trials(scores, trials):
    # keep target face column
    scores_first = scores[:, [0]]
    trials_first = trials[:, [0]]

    # sort alternative columns
    scores_rest = scores[:, 1:]
    trials_rest = trials[:, 1:]

    # get sorting indices based on scores
    sort_idx = np.argsort(scores_rest, axis=1)

    # apply same sorting to both arrays
    sorted_scores_rest = np.take_along_axis(scores_rest, sort_idx, axis=1)
    sorted_trials_rest = np.take_along_axis(trials_rest, sort_idx, axis=1)

    # combine target face column back
    sorted_scores = np.concatenate([scores_first, sorted_scores_rest], axis=1)
    sorted_trials = np.concatenate([trials_first, sorted_trials_rest], axis=1)

    return sorted_scores, sorted_trials

def compute_models_on_subjects(main_csv_path, scaled_dict, participant_column):

    df = pd.read_csv(main_csv_path)

    df["Face Click Order"] = df["Face Click Order"].apply(invert_face_order)

    Models_on_Subjects = {}

    for model_name, embs in scaled_dict.items():

        Models_on_Subjects[model_name] = {}

        for participant_id, sub_df in tqdm(df.groupby(participant_column)):

            # ----- Extract scores -----
            parsed_lists = sub_df["Face Click Order"]
            expanded = pd.DataFrame(parsed_lists.tolist())
            expanded.index = sub_df.index

            result_df = pd.concat([sub_df[["Target Face"]], expanded], axis=1)
            scores = result_df.to_numpy()

            # ----- Extract trials -----
            desired_columns = ["Target Face", "Face1", "Face2", "Face3", "Face4"]
            trials = sub_df[desired_columns].to_numpy() - 1

            standard_scores, standard_trials = sort_scores_and_trials(scores, trials)

            Corr = calculate_similarity_alignment(
                embs,
                standard_trials,
                standard_scores
            )

            Models_on_Subjects[model_name][participant_id] = Corr

    return Models_on_Subjects

def plot_model_performance_on_Subjects(correlations, model_order):
    #matplotlib.use('cairo')
    df = pd.DataFrame(correlations)

    # Reorder columns based on the provided list
    df = df[model_order]

    total_subjects = len(df)

    # Count top‑1 wins
    top1_counts = df.idxmax(axis=1).value_counts()

    # Count top‑3 presence
    top3_counts = {model: 0 for model in df.columns}
    for _, row in df.iterrows():
        top_three_models = row.sort_values(ascending=False).head(3).index
        for model in top_three_models:
            top3_counts[model] += 1

    models = df.columns.tolist()

    # Convert counts → percentages
    top1 = [(top1_counts.get(model, 0) / total_subjects) * 100 for model in models]
    top3 = [(top3_counts[model] / total_subjects) * 100 for model in models]

    trimmed_labels = [m[:-5] if len(m) > 5 else m for m in models]

    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.bar(x - width/2, top1, width, label='Highest Correlation')
    plt.bar(x + width/2, top3, width, label='Top-3 Correlation')

    plt.xticks(x, trimmed_labels, rotation=45, ha='right')
    plt.ylabel("Percentage of total Subjects")
    plt.legend()
    plt.tight_layout()
    plt.grid(True)

    # Save the plot as a PDF
    plt.savefig("Materials\\Illustrated_Results\\similarity_alignment_individual_level.pdf")
    plt.show()