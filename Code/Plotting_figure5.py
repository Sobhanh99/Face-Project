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
import json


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

ACCs_on_AVFS = {'ARCFace100_glint360k_embs': [],
 'ARCFace50_glint360k_embs': [],
 'ARCFace34_glint360k_embs': [],
 'swinface_embs': [],
 'ARCFace18_glint360k_embs': [],
 'Facenet_embs': [],
 'Facenet512_embs': [],
 'Dlib_embs': [],
 'VGG-Face_embs': [],
 'GhostFaceNet_embs': [],
 'SFace_embs': [],
 'DeepFace_embs': [],
 'OpenFace_embs': [],
 'DeepID_embs': []
}

models_AUC_list = []

# Load AVFS odd_one_out trials
AVFS_file_path = r"Materials/AVFS/trials/ooo_test_novel_stimuli.json"

# Read the JSON file
with open(AVFS_file_path, "r", encoding="utf-8") as f:
    AVFS_Data = json.load(f)
    
for n, i in enumerate(AVFS_Data.keys()):
    if n == 0:
        trials = AVFS_Data[i]["triplet_questions"]
        odd_ones = AVFS_Data[i]["odd_one_out_positions"]
    if n > 0:
        trials = np.concatenate([trials, AVFS_Data[i]["triplet_questions"]], axis = 0)
        odd_ones = np.concatenate([odd_ones, AVFS_Data[i]["odd_one_out_positions"]], axis = 0)


AUCs_org = []
AUCs_transformed = []

for model_name in model_names:
    # Calculate Accuracy on AVFS Dataset
    embs_avfs = np.load(f"Materials/AVFS/embs/{model_name}.pkl", allow_pickle=True)
    for img in embs_avfs.keys():
        embs_avfs[img] = embs_avfs[img] / np.sqrt(np.sum(np.square(embs_avfs[img]), axis=0))


    # -----------------------------------
    # Load single PCA and weight matrix
    # -----------------------------------
    PCA_mean = np.load(f"Materials/Trained_Ws_PCs/PCs/{model_name}_PCA_mean.npy")
    pca_trans =  np.load(f"Materials/Trained_Ws_PCs/PCs/{model_name}_PCA_trans.npy")
    weights    = np.load(f"Materials/Trained_Ws_PCs/Ws/{model_name}_W.npy")

    # ---------------------
    # Transform embeddings 
    # ---------------------
    for img in embs_avfs.keys():
        embs_avfs[img] = embs_avfs[img] - PCA_mean
    fs_with_pc = matmul_dict(embs_avfs, pca_trans.T)
    new_fs_with_pc = matmul_dict(fs_with_pc, weights)

    # ----------------------------------------------------------
    # Evaluate accuracy in both original and transformed spaces
    # ----------------------------------------------------------
    accuracy_org = calculate_similarity_alignment_AVFS(embs_avfs, trials, odd_ones)
    ACCs_on_AVFS[model_name].append(accuracy_org)
    
    accuracy_transformed = calculate_similarity_alignment_AVFS(new_fs_with_pc, trials, odd_ones)
    ACCs_on_AVFS[model_name].append(accuracy_transformed)
    
    # Calculate AUC on Recognition Dataset
    positive_pairs = np.load('Materials/Recognition_task_pairs/positive_pairs.npy')
    negative_pairs = np.load('Materials/Recognition_task_pairs/negative_pairs.npy')
                
    # Load embeddings (single file, no folds)
    embeddings = np.load( f'Materials/Recognition_task_images_embeds/{model_name}.pkl', allow_pickle=True)
    
    embs = embeddings.copy()
    for img in embeddings.keys():
         # L2-normalize the original embedding
         embs[img] = embs[img] / np.sqrt(np.sum(np.square(embs[img]), axis=0))
         
    final_auc_org = calculate_recognition_performance(embs, positive_pairs, negative_pairs)
    AUCs_org.append(final_auc_org)
    
    embs = embeddings.copy()
    for img in embeddings.keys():
         # L2-normalize the original embedding
         embs[img] = embs[img] / np.sqrt(np.sum(np.square(embs[img]), axis=0))
         embs[img] = embs[img] - PCA_mean
         # Project with PCA
         embeds_pca = np.matmul(embs[img], pca_trans.T)
         # Transform the perceptual space using trained transformation matrix
         embs[img] = np.matmul(embeds_pca, weights)
            
    final_auc_transformed = calculate_recognition_performance(embs, positive_pairs, negative_pairs)
    AUCs_transformed.append(final_auc_transformed)

log_AUCs=[]
log_AUCs_transformed=[]
for i in AUCs_org:
    log_AUCs.append(-1*(np.log10(1-i)))

for i in AUCs_transformed:
    log_AUCs_transformed.append(-1*(np.log10(1-i)))
    
# -----------------
# PLot the Figure
# -----------------
#matplotlib.use('cairo')
plt.figure(figsize=(15, 10))

x_category1 = np.array(log_AUCs)
y_category1 = np.array([ACCs_on_AVFS[k][0] for k in ACCs_on_AVFS.keys()])

x_category2 = np.array(log_AUCs_transformed)
y_category2 = np.array([ACCs_on_AVFS[k][1] for k in ACCs_on_AVFS.keys()])

# Plot the scatter points
plt.scatter(x_category1, y_category1, color='blue', s=200, label='Original')
plt.scatter(x_category2, y_category2, color='red', s=200, label='transformed')

# Set plot limits and labels
plt.xlim(0, 7.1)
plt.ylim(30, 55)
plt.xlabel(r'$-log_{10}(1 - AUC)$')
plt.ylabel('Accuracy(%)')
plt.legend()
plt.grid(True)

# Save the plot as a PDF
plt.savefig("Materials\\Illustrated_Results\\recognition_similarity_on_AVFS.pdf")

plt.show()