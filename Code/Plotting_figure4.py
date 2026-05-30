import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()
import os
import warnings
warnings.filterwarnings("ignore")
import cffi as cairo
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from os import path
import matplotlib.gridspec as gridspec


from utils import *



folder_path = r"Materials/Similarity_task_images_embeds"
array_dict = {}

for filename in os.listdir(folder_path):
    if filename.endswith(".npy"):
        array_name = os.path.splitext(filename)[0]
        array_path = os.path.join(folder_path, filename)
        array_data = np.load(array_path)
        array_dict[array_name] = array_data

scaled_dict = {}
for key, arr in array_dict.items():
    scaled_arr = np.zeros(arr.shape)
    for b in range(arr.shape[0]):
        scaled_arr[b] = arr[b]/tf.sqrt(tf.reduce_sum(tf.square(arr[b]), axis=0))
    scaled_dict[key] = scaled_arr


model_names = scaled_dict.keys()

model_names = ["ARCFace100_glint360k_embs", "ARCFace50_glint360k_embs","ARCFace34_glint360k_embs", "swinface_embs",
"ARCFace18_glint360k_embs" , "Facenet_embs", "Facenet512_embs", "Dlib_embs" ,"VGG-Face_embs", "GhostFaceNet_embs",
               "SFace_embs", "DeepFace_embs", "OpenFace_embs", "DeepID_embs"]

basedir="Materials\\Cross_folds_splits"
positive_pairs = np.load('Materials/Recognition_task_pairs/positive_pairs.npy')
negative_pairs = np.load('Materials/Recognition_task_pairs/negative_pairs.npy')

original_Corr = []
transformed_Corr = []
original_AUC = []
transformed_AUC = []

for model_name in model_names:
    
    print(f"Processing model: {model_name}")
    
    test_corr_transformed_space = np.zeros((5, 10))
    auc_transformed_space = np.zeros((5, 10))
    
    original_Corr_of_model = []
    for tfold in range(1, 6):

        test_trials = np.load((path.join(basedir, f"f{tfold}_test.npy")))
        test_scores = np.load((path.join(basedir, f"f{tfold}_test_score.npy")))

        for vfold in range(1, 11):
            PCA_mean = np.load(f"Materials\\Trained_Ws_PCs_cross_folds\\PCs\\{model_name}f{tfold}_f{vfold}_PCA_mean.npy")
            PCA_trans = np.load(f"Materials\\Trained_Ws_PCs_cross_folds\\PCs\\{model_name}f{tfold}_f{vfold}_PCA_trans.npy")
            W = np.load(f"Materials\\Trained_Ws_PCs_cross_folds\\Ws\\{model_name}_W_fold_test{tfold}_val{vfold}.npy")
            # Calculate AUC
            embeddings = np.load( f'Materials\\Recognition_task_images_embeds\\{model_name}.pkl', allow_pickle=True)
            embs = embeddings.copy()
            for img in embeddings.keys():
                 # L2-normalize the original embedding
                 embs[img] = embs[img] / np.sqrt(np.sum(np.square(embs[img]), axis=0))
            # In original space (Only in one fold needs to be calculated)
            if tfold == 1 and vfold == 1:
                original_AUC.append(calculate_recognition_performance(embs, positive_pairs, negative_pairs))
            # In transformed space
            for img in embs.keys():
                embs[img] = embs[img] - PCA_mean
            fs_with_pc = matmul_dict(embs, PCA_trans.T)
            transformed_fs = matmul_dict(fs_with_pc, W)
            auc_transformed_space[tfold-1][vfold-1] = calculate_recognition_performance(transformed_fs, positive_pairs, negative_pairs)
            
            # Calculate Similarity Alignment
            embs = scaled_dict[model_name].copy()
            # In Original Space
            if vfold == 1: # Only one fold in each tfold is needed
                original_Corr_of_model.append(calculate_similarity_alignment(embs, test_trials, test_scores))
            # In Transformed Space
            for i in range(embs.shape[0]):
                embs[i] = embs[i] - PCA_mean
            fs_with_pc = tf.matmul(embs, PCA_trans.T)
            transformed_fs = tf.matmul(fs_with_pc, W)
            test_corr_transformed_space[tfold-1][vfold-1] = calculate_similarity_alignment(transformed_fs, test_trials, test_scores)
    
    original_Corr.append(original_Corr_of_model)
    transformed_Corr.append(test_corr_transformed_space)
    transformed_AUC.append(auc_transformed_space)

# Plot the trade-off
#matplotlib.use("cairo")

transformed_corr = np.vstack([row_means_5x10(a) for a in transformed_Corr])
transformed_auc  = np.vstack([row_means_5x10(a) for a in transformed_AUC])

org_corr = np.vstack([as_5(a) for a in original_Corr])
org_auc = np.asarray(original_AUC, dtype=float)

mean_trans_corr, se_trans_corr = mean_and_se_across5(transformed_corr)
mean_org_corr,   se_org_corr   = mean_and_se_across5(org_corr)

mean_trans_auc = transformed_auc.mean(axis=1)
mean_org_auc   = org_auc

# APPLY LOG FUNCTION
trans_log_auc = safe_log(mean_trans_auc)
org_log_auc   = safe_log(mean_org_auc)

# Illustrate the PLOT
fig = plt.figure(figsize=(15, 10))
gs = gridspec.GridSpec(2, 1, height_ratios=[5, 1])

ax1 = plt.subplot(gs[0])

# Scatters are averages
ax1.scatter(org_log_auc, mean_org_corr, s = 200, color='blue', label='Original')
ax1.scatter(trans_log_auc, mean_trans_corr, s = 200, color='red', label='Transformed')

ax1.set_ylim(0.1, 0.42)
ax1.set_xlim(0, 7.1)
ax1.set_ylabel('Correlation')
ax1.set_xlabel(r'$-log_{10}(1 - AUC)$')
ax1.legend()
ax1.grid(True)


plt.tight_layout()
plt.savefig(r"Materials\\Illustrated_Results\\recognition_similarity_cross_folds.pdf")
plt.show()