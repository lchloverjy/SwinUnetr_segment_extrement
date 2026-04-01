# SwinUnetr_segment_extrement
SwinUNETR segmented six CTA regions (LA, LV, RA, RV, PVs, LAA); radiomic features were extracted, filtered by SelectKBest, and combined with clinical variables for machine learning.



## README: Deep Learning & Radiomics Predictive Pipeline ##

### Overview
This repository contains a complete Python pipeline for 3D medical image segmentation, radiomics feature extraction, feature selection, and the construction of machine learning models to predict electrical cardioversion outcomes.

#### Part 1: 3D Image Segmentation
SwinUnetr_model.py (Model Training)

Functionality: Trains a deep learning segmentation model using the Swin UNETR architecture (via the MONAI framework) on 3D cardiac images (specifically targeting the right atrium).

Key Components: Uses extensive data augmentations (cropping, flipping, intensity shifts). It calculates the Dice loss and saves the best model based on the validation Dice metric.

inference.py (Model Prediction)

Functionality: Loads the trained Swin UNETR model to perform sliding-window inference on new, unseen 3D NIfTI images.

Output: Automatically generates and saves the predicted 3D segmentation masks (*_seg.nii.gz).

#### Part 2: Radiomics Feature Extraction & Selection
extract_feature.py (Feature Extraction)

Functionality: Uses the pyradiomics library to extract quantitative features from the 3D images based on the segmentation masks generated in Part 1.

Key Components: Extracts shape, first-order, and texture features (GLCM, GLRLM, GLSZM, GLDM, NGTDM) with normalized pixel spacing, saving the results to a CSV file.

select_pyradiomics_feature.py (Feature Selection)

Functionality: Identifies the optimal subset of radiomics features that are common across 6 different heart regions (LA, LAA, LV, PV, RA, RV).

Key Components: Evaluates multiple machine learning models using SelectKBest and Stratified K-Fold cross-validation to find the feature count that yields the highest AUC. Outputs a comparison chart of AUC vs. feature count.

#### Part 3: Predictive Modeling & Validation
clinical_model.py (Clinical Baseline Model)

Functionality: Trains and evaluates 6 standard machine learning models (Logistic Regression, SVM, KNN, Naive Bayes, Random Forest, XGBoost) using purely clinical data.

Key Components: Calculates evaluation metrics (AUC, Accuracy, F1, Sensitivity, Specificity) with 95% Confidence Intervals using 1000 Bootstrap iterations. Outputs ROC curves.

establish_model_and_external_validation.py (Fused Model & Validation)

Functionality: Constructs a combined Clinical-Radiomics predictive model. First, it trains an SVM to generate a "Rad-Score" from selected radiomics features. It then fuses this Rad-Score with clinical features to train the final 6 ML models.

Key Components: Evaluates the fused models on an internal test set and external validation cohorts (including ComBat-harmonized data), generating comprehensive performance tables and smoothed ROC curves.

#### Part 4: Model Interpretability
each_region_SHAP.py (SHAP Analysis)

Functionality: Evaluates regional SVM models and uses SHAP (SHapley Additive exPlanations) to interpret how individual radiomics features impact the model's predictions.

Output: Generates SHAP summary plots (bee swarm plots) and feature importance bar charts for each of the 6 heart regions, saving the exact importance scores to CSV files.

Requirements
Python: 3.8+

Deep Learning: torch, monai

Radiomics: pyradiomics, SimpleITK

Machine Learning: scikit-learn, xgboost, shap

Data Processing/Plotting: pandas, numpy, matplotlib, seaborn, scipy