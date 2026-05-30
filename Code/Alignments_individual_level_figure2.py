import pickle
from utils import *
import os
import tensorflow as tf
from Alignments_individual_level_utils import *

"""
To see Illustrate the results faster, you can bypass the correlation calculating process by running only the Part2 
"""
##################################### Part1 ####################################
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

    main_csv_path = "Materials\\split_data\\Similarity_ranking_data.csv"
    participant_column = "Participant Number"

    Models_on_subjects = compute_models_on_subjects(
        main_csv_path,
        scaled_dict,
        participant_column
    )

    with open("Materials\\models_on_subjects.pkl", "wb") as f:
        pickle.dump(Models_on_subjects, f)

##################################### Part2 ####################################
with open("Materials\\Models_on_subjects.pkl", "rb") as f:
   Models_on_subjects = pickle.load(f)

# manually reorder x axis based on AUC performance
model_order = [
    "ARCFace100_glint360k_embs", "ARCFace50_glint360k_embs", "ARCFace34_glint360k_embs",
    "swinface_embs", "ARCFace18_glint360k_embs", "Facenet_embs", "Facenet512_embs",
    "Dlib_embs", "VGG-Face_embs", "GhostFaceNet_embs", "SFace_embs", "DeepFace_embs",
    "OpenFace_embs", "DeepID_embs", "StyleGAN2_embs", "AAM_embs"
]

plot_model_performance_on_Subjects(Models_on_subjects, model_order)