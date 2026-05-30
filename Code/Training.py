import numpy as np
import pickle
import tensorflow as tf
from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()
import os
from os import path
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")

from Transformation_matrix_trainer_model import *

# Import Embedings
folder_path = r"Materials/Similarity_task_images_embeds"
array_dict = {}

for filename in os.listdir(folder_path):
    if filename.endswith(".npy"):
        array_name = os.path.splitext(filename)[0]
        array_path = os.path.join(folder_path, filename)
        array_data = np.load(array_path)
        array_dict[array_name] = array_data

# Implement L2 Normalization before training
scaled_dict = {}

for key, arr in array_dict.items():
    scaled_arr = np.zeros(arr.shape)
    for b in range(arr.shape[0]):
        scaled_arr[b] = arr[b]/tf.sqrt(tf.reduce_sum(tf.square(arr[b]), axis=0))
    scaled_dict[key] = scaled_arr


Optimizer = tf.keras.optimizers.Adam(learning_rate = 0.002,  clipvalue=0.5,)
Loss              =  'binary_crossentropy'
Metrics           = ['accuracy', 
                     tf.keras.metrics.Precision(), 
                     tf.keras.metrics.Recall(),
                     tf.keras.metrics.AUC(),
                     tf.keras.metrics.TruePositives(),
                     tf.keras.metrics.TrueNegatives(),
                     tf.keras.metrics.PrecisionAtRecall(0.5),
                     tf.keras.metrics.SensitivityAtSpecificity(0.5)]



with open("Materials/Regularization_terms.pkl", "rb") as f:
    reg_term = pickle.load(f)

model_names = scaled_dict.keys()

basedir="Materials/Split_data"

train_trials = np.load((path.join(basedir, "train.npy")))
train_scores = np.load((path.join(basedir, "train_scores.npy")))
val_trials = np.load((path.join(basedir, "val.npy")))
val_scores = np.load((path.join(basedir, "val_scores.npy")))

for model_name in model_names:
    print(f"Processing model: {model_name}")
    embs = scaled_dict[model_name]

    print(f"Getting number of needed PCs for model: {model_name}")
    n_PCs = 100
    
    embs = scaled_dict[model_name]
    if embs.shape[1] > np.unique(train_trials).shape[0]:
        total_dims = np.unique(train_trials).shape[0]
    else:
        total_dims=embs.shape[1]

    new_l1_reg = reg_term['l1'][model_name]
    new_l2_reg = reg_term['l2'][model_name]


    pca = PCA(n_components=total_dims)
    pca.fit(embs[np.unique(train_trials).astype(np.int32)])
    transformed_data_X0_pc = pca.transform(embs)
    
    PCA_mean  = pca.mean_
    np.save(f"Materials/Trained_Ws_PCs/PCs/{model_name}_PCA_mean", PCA_mean)
    PCA_trans = pca.components_
    np.save(f"Materials/Trained_Ws_PCs/PCs/{model_name}_PCA_trans", PCA_trans)


    X_train = np.zeros((train_trials.shape[0], 3, total_dims + 1))
    for i in range(train_trials.shape[0]):
        for a in range(3):
            X_train[i, a, :total_dims] = transformed_data_X0_pc[train_trials[i, a].astype(np.int32)]
            X_train[i, a, total_dims]  = train_scores[i, a]


    X_val = np.zeros((val_trials.shape[0], 3, total_dims + 1))
    for i in range(val_trials.shape[0]):
        for a in range(3):
            X_val[i, a, :total_dims] = transformed_data_X0_pc[val_trials[i, a].astype(np.int32)]
            X_val[i, a, total_dims]  = val_scores[i, a]


    filepath = f"Materials/Trained_Ws_PCs/Ws_h5_Format/{model_name}_W.weights.h5"

    input_shape = (3, total_dims)
    Input_layer = tf.keras.layers.Input(shape=input_shape, name='input')
    model = Transformation_matrix_trainer(
        total_dims=total_dims,
        n_PCs=n_PCs,
        l1_regularization=new_l1_reg,
        l2_regularization=new_l2_reg
    )
    model.build(input_shape)
    Output_layer = model(Input_layer)
    final_model = tf.keras.Model(Input_layer, Output_layer)
    model.reinitialize_weights()

    Optimizer = tf.keras.optimizers.Adam(learning_rate=0.002, clipvalue=0.5)
    model.compile(optimizer=Optimizer, loss=Loss, metrics=Metrics)

    Callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=filepath,
            monitor='val_loss',
            save_best_only=False,
            save_weights_only=True,
            verbose=0                    
        )
    ]

    history = model.fit(
        x=X_train,
        y=np.zeros((X_train.shape[0], 1)),
        validation_data=(X_val, np.zeros((X_val.shape[0], 1))),
        batch_size=256,
        callbacks=Callbacks,
        epochs=30,
        verbose=0
    )

    W_head = model.get_weights()[0]      
    tail_scale = model.get_weights()[1] 

    n_PCs = W_head.shape[0]
    tail_dim = total_dims - n_PCs


    top_left = W_head
    top_right = np.zeros((n_PCs, tail_dim))
    bottom_left = np.zeros((tail_dim, n_PCs))
    bottom_right = tail_scale * np.eye(tail_dim)

    top = np.concatenate([top_left, top_right], axis=1)
    bottom = np.concatenate([bottom_left, bottom_right], axis=1)

    W_full = np.concatenate([top, bottom], axis=0)
    np.save(f"Materials/Trained_Ws_PCs/Ws/{model_name}_W", W_full)