import numpy as np
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()
import os
from os import path
import matplotlib
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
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

corr_all= []
corr_USAFD = []
corr_cfd = []
AUCs_org = []
with open("Materials\\Results\\Models_Alignment.pkl", "rb") as f:
    Models_Alignment = pickle.load(f)

for model_name in model_names:
    print(f"Processing model: {model_name}")
    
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
    corr_cfd.append(Models_Alignment[model_name][0])
    corr_USAFD.append(Models_Alignment[model_name][1])
    corr_all.append(Models_Alignment[model_name][2])

log_AUCs=[]
for i in AUCs_org:
    log_AUCs.append(-1*(np.log10(1-i)))
    
    
# Plot Figure 
#matplotlib.use("cairo")

# Create figure with custom grid
fig = plt.figure(figsize=(15, 10))

# Main scatter plot
plt.scatter(log_AUCs, corr_all, s=120, c='blue', marker='o', label='all')
plt.scatter(log_AUCs, corr_USAFD, s=120, c='red', marker='^', label='USAFD')
plt.scatter(log_AUCs, corr_cfd, s=120, c='green', marker='s', label='cfd')

# Set explicit axis ranges
plt.xlim(0, 7.1)
plt.ylim(0.05, 0.40)
plt.ylabel('Correlation')
plt.legend()
plt.xlabel(r'$-log_{10}(1 - AUC)$')
plt.grid(True)

plt.tight_layout()
plt.savefig(f"Materials\\Illustrated_Results\\recognition_similarity.pdf")

plt.show()