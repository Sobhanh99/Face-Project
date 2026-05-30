import numpy as np
import matplotlib.pyplot as plt
from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")
from scipy.spatial.distance import euclidean
from sklearn.metrics import roc_curve, auc
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import matplotlib
import pickle
import pandas as pd

def calculate_similarity_alignment(embs, trials, scores):
    E_D = squareform(pdist(embs, 'euclidean'))

    model_order = np.zeros((trials.shape[0], 5), dtype=np.int16)
    for i in range(trials.shape[0]):
        distances = [E_D[trials[i, 0], trials[i, j]] for j in range(1, 5)]
        model_order[i, 0] = trials[i, 0]
        model_order[i, 1:] = np.argsort(distances) + 1
    
    Corr_list=[]
    for idx, order in enumerate(model_order):
        Corr, _ =  spearmanr(np.argsort(scores[idx,1:]) + 1, order[1:].tolist())
        if not np.isnan(Corr):
            Corr_list.append(Corr)
    
    return np.mean(Corr_list)

def calculate_recognition_performance(embs, positive_pairs, negative_pairs):
    positive_distances = calculate_distances(positive_pairs, embs)
    negative_distances = calculate_distances(negative_pairs, embs)
                
    distances_org = positive_distances + negative_distances
    labels_org = [1] * len(positive_distances) + [0] * len(negative_distances)
    final_auc = evaluate_and_plot_roc(distances_org, labels_org, pos_label=0)
    if final_auc == 1.0:
        final_auc = 0.9999999
        
    return final_auc

def calculate_similarity_alignment_AVFS(embs, trials, odd_ones):
    
    result_transformed = []
    for a in range(trials.shape[0]):
        imgs_embs_transformed = []
        for b in range(trials.shape[1]):
            img = str(trials[a, b])
            imgs_embs_transformed.append(embs[img])
        pred = find_odd_image_simple(imgs_embs_transformed)
        result_transformed.append(pred==odd_ones[a])
        
    return np.round(np.mean(result_transformed) * 100, 4)

def matmul_dict(input_dict, specific_matrix):
    output_dict = {}
    for key, matrix in input_dict.items():
        result = np.matmul(matrix, specific_matrix)
        output_dict[key] = result
    return output_dict

def find_odd_image_simple(image_features):
    if len(image_features) != 3:
        raise ValueError("This function only works with three images.")
    
    d01 = euclidean(image_features[0], image_features[1])
    d02 = euclidean(image_features[0], image_features[2])
    d12 = euclidean(image_features[1], image_features[2])
    
    if d01 <= d02 and d01 <= d12:
        odd_image_index = 2
    elif d02 <= d01 and d02 <= d12:
        odd_image_index = 1
    else:
        odd_image_index = 0
    
    return odd_image_index

def calculate_distances(pairs, embeddings):
    distances = []
    for pair in pairs:
        try:
            emb1 = np.array(embeddings[pair[0]])
            emb2 = np.array(embeddings[pair[1]])
            distances.append(np.linalg.norm(emb1 - emb2))
        except KeyError as e:
            print(f"Missing embedding for {e}")
    return distances

def evaluate_and_plot_roc(distances, labels, pos_label=1):
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(labels, distances, pos_label=pos_label, drop_intermediate=False )
    roc_auc = auc(fpr, tpr)

    return roc_auc

def plot_model_performance_on_Subjects(correlations, model_order):
    matplotlib.use('cairo')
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
    plt.ylabel("Percentage of Subjects (%)")
    plt.title("Models' alignment with Subjects")
    plt.legend()
    plt.tight_layout()
    plt.grid(True)

    # Save the plot as a PDF
    plt.savefig("Materials\\Models_alignment_with_Subjects.pdf")
    plt.show()

def safe_log(x, eps=1e-12):
    """
    Stable log function you specified:
    -log10(1 - x)
    """
    x = np.asarray(x, dtype=float)
    return -1 * (np.log10(1 - np.maximum(x, eps)))

def row_means_5x10(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (5, 10):
        raise ValueError(f"Expected (5,10), got {x.shape}")
    return x.mean(axis=1)

def as_5(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size != 5:
        raise ValueError("Expected length 5")
    return x


def mean_and_se_across5(x):
    means = x.mean(axis=1)
    ses = x.std(axis=1, ddof=1) / np.sqrt(x.shape[1])
    return means, ses
