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


"""
To see Illustrate the results faster, you can bypass the correlation calculating process by running only the Part2 
"""

################### Part1 ############################
if 1:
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


    basedir="Materials\\Split_data"
    models_names = scaled_dict.keys()
    Models_alignment = {}

    CFD_trials = np.load((path.join(basedir, "CFD_Similarity_trials.npy")))
    CFD_scores = np.load((path.join(basedir, "CFD_Similarity_scores.npy")))
    USAFD_trials = np.load((path.join(basedir, "USAFD_Similarity_trials.npy")))
    USAFD_scores = np.load((path.join(basedir, "USAFD_Similarity_scores.npy")))
    All_trials = np.load((path.join(basedir, "All_Similarity_trials.npy")))
    All_scores = np.load((path.join(basedir, "All_Similarity_scores.npy")))
    n = 0
    for model_name in models_names:
        n+=1
        print(f"Processing {model_name[:-5]}")
        embs = scaled_dict[model_name]
        CFD_Corr = calculate_similarity_alignment(embs, CFD_trials, CFD_scores)
        USAFD_Corr = calculate_similarity_alignment(embs, USAFD_trials, USAFD_scores)
        All_Corr = calculate_similarity_alignment(embs, All_trials, All_scores)

        Models_alignment[model_name] = [CFD_Corr, USAFD_Corr, All_Corr]

    with open("Materials\\Models_alignment.pkl", "wb") as f:
        pickle.dump(Models_alignment, f)


###################  Part2 ############################
with open("Materials\\Models_alignment.pkl", "rb") as f:
    Models_alignment = pickle.load(f)

# Illustrate the Barplot
#matplotlib.use("cairo")

# Manual key order (sorted based on AUC performance)
key_order = [
    "ARCFace100_glint360k_embs", "ARCFace50_glint360k_embs", "ARCFace34_glint360k_embs",
    "swinface_embs", "ARCFace18_glint360k_embs", "Facenet_embs", "Facenet512_embs",
    "Dlib_embs", "VGG-Face_embs", "GhostFaceNet_embs", "SFace_embs", "DeepFace_embs",
    "OpenFace_embs", "DeepID_embs", "StyleGAN2_embs", "AAM_embs"
]

colors = ['red', 'blue', 'green']

# Reorder according to the manual key order
keys = key_order
values = [Models_alignment[k] for k in key_order]

categories = len(values[0])
x = np.arange(len(keys))
width = 0.25

fig, ax = plt.subplots(figsize=(20, 8))
categories_labels = ["CFD", "USAFD", "All"]

# Plot the bars
for i in range(categories):
    ax.bar(
        x + i * width,
        [v[i] for v in values],
        width,
        label=categories_labels[i],
        color=colors[i]
    )

# specify model names
short_labels = [k[:-5] for k in keys]

ax.set_xlabel('Models Name')
ax.set_ylabel('Correlation')

ax.set_xticks(x + width * (categories - 1) / 2)
ax.set_xticklabels(short_labels)

# Rotate models names to see better
plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
plt.grid(True)

ax.set_ylim((0, 0.42))
ax.legend()

# Z-Value axis
ax2 = ax.twinx()
ax2.set_ylabel('z-value', color='black')
ax2.tick_params(axis='both', which='major')

ax2.set_ylim(
    (ax.get_ylim()[0] + 0.000350948275862069) / 0.0030954317536144005,
    (ax.get_ylim()[1] + 0.000350948275862069) / 0.0030954317536144005
)

plt.tight_layout()
plt.savefig("Materials\\Illustrated_Results\\similarity_alignment.pdf")
plt.show()