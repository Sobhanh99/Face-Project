# Face-Project
Trade-off between performance and human-like perception in face recognition models

This repository contains required code to run the analyses, train transformation matrices, and reproduce the figures from our paper: “Trade-off between performance and human-like perception in face recognition models.”
Below is a brief description of each script. For full methodological details, please refer to the paper.
For full Materials: https://doi.org/10.5281/zenodo.20002024

### Alignments_figure2.py
Computes the alignment between each model’s face space and human similarity rankings, plotting Figures 2A and 2B.
### Alignments_individual_level_figure2.py
Performs the same analysis at the individual participant level, generating Figure 2C. Functions used in this script are defined in Alignments_individual_level_utils.py.
### AUC_corr_figure2.py
Computes recognition AUC of the models on the CFD database, along with each model’s alignment with human perceptual similarity, producing Figure 2E.
### Transformation_matrix_trainer_model.py
A TensorFlow-based model that learns a linear transformation matrix to align a model’s face space with human perceptual similarity.
### Peceptual_Space_Constructor_model.py
A TensorFlow-based model that constructs the Ideal perceptual space, which has the maximum alignment with subjects’ similarity judgments.
### Training_cross_folds_figure4.py
Runs nested cross-validation (outer 5-folds and inner 10-folds; trials with 72% of face images for training, 8% for validation and 20% for testing). Trains transformation matrices for each model and fold using Transformation_matrix_trainer_model.py.
### Plotting_figure4.py
Applies the learned transformation matrices and evaluate alignments (i.e., correlations) with human perceptual similarity on held-out test fold trials (i.e., trials including faces not seen during training of the transformation matrices). It also computes recognition AUC of the transformed spaces on the CFD database. The obtained values (correlations and AUCs) are first averaged across the inner 10 folds and then across the outer 5 folds. The same analyses are performed for the original (untransformed) face spaces (correlation values averaged across the outer 5 folds), ultimately generating Figure 4B.
### Training.py
Trains one transformation matrix for each model (90% training, 10% validation).
### Plotting_figure5.py
Applies trained transformation matrices and evaluate alignments on the AVFS dataset. It also computes the recognition AUC of the transformed spaces on the CFD database. It does the exact same for the original (untransformed) face spaces and finally generates Figure 5.
Before running the script, please download the “ooo_test_novel_stimuli.json” file from the AVFS repository below:
https://github.com/SonyResearch/a_view_from_somewhere/blob/main/docs/AVFS_README.md
and place it in the “Materials/AVFS/trials” directory.
### Plotting_spaces_figures3_and_4.py
Visualizes original and transformed face spaces (from cross-validation) using 2D MDS, producing figures shown in Figures 3 and 4C. Supporting functions are defined in Plotting_spaces_utils.py.
### utils.py
Contains utility functions used across multiple scripts.
