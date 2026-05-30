import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import MDS
from scipy.spatial.distance import pdist, squareform
import cffi as cairo
from scipy.stats import pearsonr
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Tuple, Union

from Plotting_spaces_utils import *

# Diractories
base_dir_Ws= "Materials\\Trained_Ws_PCs_cross_folds\\Ws"
base_dir_pca_trans = "Materials\\Trained_Ws_PCs_cross_folds\\PCs"
base_dir_embs= "Materials\\Similarity_task_images_embeds"


#Gender
female =np.load("Materials\\Categories\\Female.npy").tolist()
male = np.load("Materials\\Categories\\Male.npy").tolist()

#Race
asian=np.load("Materials\\Categories\\Asian.npy").tolist()
african=np.load("Materials\\Categories\\African.npy").tolist()
european= np.load("Materials\\Categories\\European.npy").tolist()

#Age
age30=np.load("Materials\\Categories\\Age30.npy").tolist()
age45=np.load("Materials\\Categories\\Age45.npy").tolist()
age60=np.load("Materials\\Categories\\Age60.npy").tolist()
age60plus = np.load("Materials\\Categories\\Age60plus.npy").tolist()

# Exclude Unused Images
loaded_data = np.load(r"Materials\Categories\All_Used_images.npy", allow_pickle=True)
used_images = loaded_data.item()

# Gender
female = [x for x in female if x in used_images]
male = [x for x in male if x in used_images]

# Race
asian= [x for x in asian if x in used_images]
african= [x for x in african if x in used_images]
european= [x for x in european if x in used_images]


# Age
age30= [x for x in age30 if x in used_images]
age45= [x for x in age45 if x in used_images]
age60= [x for x in age60 if x in used_images]
age60plus = [x for x in age60plus if x in used_images]


# Only Test Images
test_images = np.load("Materials\\Categories\\Test_images.npy")

#Gender
female_test = [x for x in female if x in test_images]
male_test = [x for x in male if x in test_images]

#Race
asian_test= [x for x in asian if x in test_images]
african_test= [x for x in african if x in test_images]
european_test= [x for x in european if x in test_images]

#Age
age30_test= [x for x in age30 if x in test_images]
age45_test= [x for x in age45 if x in test_images]
age60_test= [x for x in age60 if x in test_images]
age60plus_test = [x for x in age60plus if x in test_images]


# Calculate Coordinates In 2D

models_names=['ARCFace100_glint360k_embs','ARCFace50_glint360k_embs', 'ARCFace34_glint360k_embs', 'swinface_embs',
'ARCFace18_glint360k_embs', 'Facenet_embs', 'Dlib_embs', 'Facenet512_embs', 'VGG-Face_embs', 'GhostFaceNet_embs', 'SFace_embs',
'DeepFace_embs', 'OpenFace_embs', 'DeepID_embs', 'StyleGAN2_embs', 'AAM_embs']
models_coords=[]
for i in tqdm(models_names):
    coords = get_coords_legend(
        embeds_base_dir=base_dir_embs,
        ws_base_dir=base_dir_Ws,
        pca_base_dir = base_dir_pca_trans,
        model_name = i,
        t_fold=1,
        v_fold=5,
        method="MDS",
        groups_all = {
        "female": female,
        "male": male,
        "white": european,
        "black": african,
        "asian": asian,
        "age30": age30,
        "age45": age45,
        "age60": age60,
        "age60plus": age60plus},
        groups_test = {
        "female": female_test,
        "male": male_test,
        "white": european_test,
        "black": african_test,
        "asian": asian_test,
        "age30": age30_test,
        "age45": age45_test,
        "age60": age60_test,
        "age60plus": age60plus_test})

    models_coords.append(coords)


coords_on_all=[]
coords_on_test=[]
for i in range(16):
    coords_on_all.append(models_coords[i]["all"])
    coords_on_test.append(models_coords[i]["test"])
    
plot_coords_grid(
    coords_on_all, 
    models_names,
    scatter_size = 0.15,  
    model_name_fontsize = 8,
    legend_fontsize = 10,
    show = True,
    save_pdf_path=r"Materials\\Illustrated_Results\\spaces_visualization_all.pdf",
    use_cairo = True,
)

plot_coords_grid(
    coords_on_test,
    models_names,
    scatter_size = 3,  
    model_name_fontsize = 8,
    legend_fontsize = 10,
    show = True,
    save_pdf_path=r"Materials\\Illustrated_Results\\spaces_visualization_test.pdf",
    use_cairo = True,
)
