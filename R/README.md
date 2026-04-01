## README for Batch Effect Harmonization and Feature Selection
### Overview
This repository contains two R scripts (combat_analysic.R and LASSO.R) designed to process clinical and radiomics data. The scripts perform batch effect correction across multi-center datasets using the ComBat method and conduct feature selection for predicting electrical cardioversion outcomes using LASSO logistic regression.

#### Part 1: Batch Effect Harmonization (combat_analysic.R)
Functionality
Data Reading & Formatting: Reads an Excel file containing multi-center clinical and radiomics features and converts specific categorical variables (e.g., electrical cardioversion, hypertension, AF-type, Batch) into factors.

ComBat Harmonization: Applies the Reference-batch ComBat algorithm to remove site-specific batch effects from the radiomics features while preserving the variance associated with the clinical outcome.

Dimensionality Reduction: Performs Principal Component Analysis (PCA) on the radiomics data both before and after harmonization.

Visualization: Generates side-by-side PCA scatter plots to visually confirm the mitigation of batch effects.

Key Components
Data Input: Reads raw data from 所有医院的影像临床特征_1.xlsx.

Harmonization Model: Utilizes the ComBat function from the sva package, using Batch "1" as the reference and protecting the "电复律" (electrical cardioversion) variable using a model matrix.

Output Files:

harmonized_1.csv: The batch-corrected radiomics dataset.

combat分析.tiff: High-resolution comparison plots of the PCA before and after harmonization.

#### Part 2: Feature Selection & Regression (LASSO.R)
Functionality
Data Preparation: Reads the clinical dataset and creates a model matrix, isolating the predictor variables from the binary outcome variable (electrical cardioversion).

LASSO Regression: Performs 10-fold cross-validated LASSO (Least Absolute Shrinkage and Selection Operator) logistic regression to identify the most predictive features and penalize overfitting.

Variable Extraction: Identifies the optimal penalty parameters (lambda.min and lambda.1se) and extracts the non-zero coefficients to find the most robust predictors.

Model Refitting: Fits a standard multivariable logistic regression model using only the variables selected by the LASSO algorithm.

Visualization: Plots the cross-validation error curve and the coefficient paths.

Key Components
Data Input: Reads baseline data from clinical.csv.

Cross-Validation: Uses cv.glmnet from the glmnet package with family = "binomial" and type.measure = "deviance".

Feature Extraction: A custom function get_nonzero automatically pulls the final list of selected variables.

Output Files:

LASSO_筛选变量_1.tiff: A high-resolution plot showing the Cross-Validation error against log(lambda).

Requirements
R environment (recommended version 4.0 or higher)

Required Packages for ComBat: sva, tidyverse, ggfortify, BiocManager, BiocParallel, gridExtra (and a package like openxlsx to read the Excel file).

Required Packages for LASSO: glmnet

Usage
Ensure all required packages are installed. If missing, the combat_analysic.R script includes a snippet to install BiocManager and sva.

Ensure your working directories and file paths (e.g., E:\AF\运行结果\... and C:\Users\HP\Desktop\...) are correctly configured for your local machine.

Workflow: Typically, you would run combat_analysic.R first to remove site variations from your multi-center data, and then pass the resulting harmonized data (alongside clinical variables) into LASSO.R for feature selection and modeling.

##### Note
Please verify that your input files contain the exact column names referenced in the scripts (e.g., 电复律, Batch, 住院号) and that missing data (NAs) are handled appropriately before executing the LASSO model matrix creation.