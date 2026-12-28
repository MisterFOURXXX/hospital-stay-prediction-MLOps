# Hospital Stay Prediction - Optimized Production Pipeline

> A production-ready MLOps pipeline for predicting hospital stay duration using stacked ensemble learning with LightGBM, XGBoost, and CatBoost. It covers the full ML lifecycle: data ingestion, PCA + SMOTE feature engineering, Optuna hyperparameter optimization, MLflow experiment tracking on DagsHub, DVC data versioning, Dockerized FastAPI inference, and AWS ECS Fargate deployment with auto-scaling.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/lightgbm-%3E%3D4.0-4b8bbe.svg)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/xgboost-%3E%3D2.0-ec4c2c.svg)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/catboost-%3E%3D1.2-ffcc00.svg)](https://catboost.ai/)
[![MLflow](https://img.shields.io/badge/mlflow-%3E%3D2.8-0194e2.svg)](https://mlflow.org/)
[![DagsHub](https://img.shields.io/badge/dagshub-%3E%3D0.3-ff6f00.svg)](https://dagshub.com/)
[![Optuna](https://img.shields.io/badge/optuna-%3E%3D3.0-4b8bbe.svg)](https://optuna.org/)
[![DVC](https://img.shields.io/badge/dvc-%3E%3D3.0-13adc7.svg)](https://dvc.org/)
[![Docker](https://img.shields.io/badge/docker-%3E%3D24.0-2496ed.svg)](https://www.docker.com/)
[![AWS](https://img.shields.io/badge/aws-ecs%20%7C%20ecr%20%7C%20fargate-ff9900.svg)](https://aws.amazon.com/)
[![FastAPI](https://img.shields.io/badge/fastapi-%3E%3D0.100-009688.svg)](https://fastapi.tiangolo.com/)

---

## Abstract

This repository is a **reproducible MLOps pipeline** for predicting hospital stay categories using a stacked ensemble of gradient boosting models — **LightGBM**, **XGBoost**, and **CatBoost** — with a logistic regression meta-learner. It operationalizes the full machine-learning lifecycle: raw hospital admission data ingestion, missing-value handling and categorical encoding, PCA dimensionality reduction (95% variance retention) and SMOTE class balancing, Optuna hyperparameter optimization (5 trials per base model, 3-fold cross-validation, seed 42), stacked ensemble training, experiment tracking with MLflow on DagsHub, data and model versioning with DVC, multi-metric evaluation (accuracy, macro precision/recall/F1, macro AUC-ROC, per-class metrics, SHAP interpretability), Dockerized FastAPI inference, and AWS ECS Fargate deployment with CPU-based auto-scaling. The work investigates whether stacked ensemble learning improves multi-class hospital length-of-stay prediction over individual models while remaining reproducible and deployable, and demonstrates how MLOps practices make healthcare ML research transparent, comparable, and production-ready.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
  - [1.1 Motivation](#11-motivation)
  - [1.2 Objective and Contributions](#12-objective-and-contributions)
- [2. Foundations and Related Work](#2-foundations-and-related-work)
  - [2.1 Hospital Stay Prediction as a Clinical ML Problem](#21-hospital-stay-prediction-as-a-clinical-ml-problem)
  - [2.2 Gradient Boosting Models](#22-gradient-boosting-models)
  - [2.3 Stacked Ensemble Learning](#23-stacked-ensemble-learning)
  - [2.4 PCA and SMOTE](#24-pca-and-smote)
  - [2.5 Hyperparameter Optimization with Optuna](#25-hyperparameter-optimization-with-optuna)
  - [2.6 Experiment Tracking and Data Versioning](#26-experiment-tracking-and-data-versioning)
  - [2.7 Reproducibility Engineering and Operational Limits](#27-reproducibility-engineering-and-operational-limits)
- [3. System Overview](#3-system-overview)
- [4. Methodology](#4-methodology)
  - [System Context](#system-context)
  - [4.1 Core Components and Workflow](#41-core-components-and-workflow)
  - [4.2 Data Collection and Preprocessing](#42-data-collection-and-preprocessing)
  - [4.3 Model and Training](#43-model-and-training)
  - [4.4 Experiment Tracking and Versioning](#44-experiment-tracking-and-versioning)
  - [4.5 Deployment as a Production Artifact](#45-deployment-as-a-production-artifact)
  - [4.6 Hardware Requirements](#46-hardware-requirements)
  - [4.7 Evaluation Strategy, Ablations, and Metrics](#47-evaluation-strategy-ablations-and-metrics)
  - [4.8 Results Interpretation](#48-results-interpretation)
- [5. Repository Structure, Installation, Usage, Configuration, and Reproducibility](#5-repository-structure-installation-usage-configuration-and-reproducibility)
  - [5.1 Repository Structure](#51-repository-structure)
  - [5.2 Initial Setup and Data Preparation](#52-initial-setup-and-data-preparation)
  - [5.3 Model Experiment: Step-by-Step](#53-model-experiment-step-by-step)
  - [5.4 Docker and AWS Deployment](#54-docker-and-aws-deployment)
  - [5.5 API Usage and Testing](#55-api-usage-and-testing)
  - [5.6 Environment Variables, Monitoring, and Troubleshooting](#56-environment-variables-monitoring-and-troubleshooting)
  - [5.7 Reproducibility](#57-reproducibility)
- [6. Ethics, Limitations, and Intended Use](#6-ethics-limitations-and-intended-use)
- [7. References](#7-references)
- [8. License](#8-license)
- [About](#about)

---

## 1. Introduction

This project is a reproducible MLOps pipeline for predicting hospital stay categories using a stacked ensemble of gradient boosting models: LightGBM, XGBoost, and CatBoost. It is designed for production deployment and educational purposes, with containerized inference on AWS ECS. The pipeline covers raw data ingestion and preprocessing, feature engineering with PCA and SMOTE, hyperparameter optimization with Optuna, stacked ensemble training with a meta-learner, experiment tracking with MLflow on DagsHub, data and model versioning with DVC, multi-metric evaluation, Dockerized inference, and AWS ECS deployment.

### 1.1 Motivation

Healthcare providers need accurate predictions of patient stay duration to optimize resource allocation, staffing, and bed management. This project investigates whether stacked ensemble learning can improve prediction accuracy over individual models while remaining reproducible and deployable, and demonstrates how MLOps practices can make healthcare ML research transparent, comparable, and production-ready. The engineering goals are reproducibility (version-controlled YAML, DVC-tracked artefacts, MLflow-tracked runs), modularity across data/features/models/evaluation/deployment, deployability via Dockerized FastAPI and AWS ECS Fargate with auto-scaling, observability through MLflow/DVC/health checks, testability via pytest with coverage, and fairness awareness through per-class metrics and demographic analysis support.

### 1.2 Objective and Contributions

The objective is to evaluate whether a stacked ensemble of Optuna-tuned gradient boosting models with PCA and SMOTE improves multi-class hospital stay prediction over individual models, and to package the resulting system as a reproducible, deployable production artefact.

**Contributions:**

- A reproducible MLOps pipeline covering data preparation, PCA + SMOTE preprocessing, Optuna tuning, stacked ensemble training, evaluation, packaging, and deployment.
- A stacked ensemble of LightGBM, XGBoost, and CatBoost with a logistic regression meta-learner trained on out-of-fold class probabilities.
- A documented ablation surface across PCA on/off, SMOTE on/off, meta-learner choice (logistic regression versus gradient boosting), and Optuna trial counts (5, 20, 50), plus default-parameter and individual-model baselines.
- A multi-metric evaluation suite reporting accuracy, macro precision, macro recall, macro F1, macro AUC-ROC, per-class metrics for stay categories (0–10, 11–20, 21–30, 31+ days), confusion matrix, and SHAP feature importance.
- A reproducible engineering stack using DVC pipeline stages, MLflow on DagsHub, fixed seed 42, Docker multi-stage builds, AWS ECR/ECS Fargate, and pytest coverage.
- An explicit clinical, ethical, fairness, and licensing statement.

---

## 2. Foundations and Related Work

### 2.1 Hospital Stay Prediction as a Clinical ML Problem

Predicting patient length-of-stay (LOS) is a canonical healthcare operations problem. Accurate LOS prediction improves bed management (knowing which patients are likely to be discharged soon helps allocate scarce beds), staffing (forecasting patient census supports shift planning), and resource allocation (anticipating long-stay patients helps route them to appropriate care units). The problem is naturally a **multi-class classification** task assigning patients to stay-duration categories: 0–10 days, 11–20 days, 21–30 days, and 31+ days. Classes are typically imbalanced, and inputs mix categorical variables (hospital code, ward type, admission type) with numerical ones (bed grade, visitors, deposit).

### 2.2 Gradient Boosting Models

Gradient boosting builds a strong learner by sequentially fitting weak learners, typically decision trees, to the residuals of the previous model. Three implementations dominate industrial tabular ML:

- **LightGBM** (Microsoft, 2017): histogram-based splits and leaf-wise tree growth; very fast on large datasets.
- **XGBoost** (Chen & Guestrin, 2016): exact and approximate split finding with regularization; strong default performance.
- **CatBoost** (Yandex, 2018): ordered target encoding and symmetric trees; excellent on datasets with many categorical features.

Each has different inductive biases; combining them via stacking reduces variance and improves robustness.

### 2.3 Stacked Ensemble Learning

Stacking (Wolpert, 1992) trains a **meta-learner** on out-of-fold predictions of multiple base models, learning how to weight their outputs and exploiting complementary strengths. In this project, base models are LightGBM, XGBoost, and CatBoost with Optuna-tuned hyperparameters, and the meta-learner is logistic regression trained on out-of-fold class probabilities from the three base models. The ensemble is more robust than any single base model at the cost of increased inference latency (three models plus a meta-learner instead of one).

### 2.4 PCA and SMOTE

Two preprocessing steps are applied before training:

- **PCA (Principal Component Analysis):** reduces the input feature space to components retaining 95% of variance. This reduces overfitting on the wide, sparse one-hot-encoded feature matrix and speeds up training.
- **SMOTE (Synthetic Minority Over-sampling Technique, Chawla et al., 2002):** generates synthetic samples for underrepresented stay categories by interpolating between existing minority-class samples, improving macro-averaged metrics on imbalanced classes.

Both are ablation surfaces that can be toggled via `params.yaml` so their contribution can be measured directly.

### 2.5 Hyperparameter Optimization with Optuna

Optuna (Akiba et al., 2019) uses Bayesian search (TPE) to explore parameter spaces. The pipeline defines a search space per base model, runs `n_trials` optimization trials with 3-fold cross-validation, logs each trial as a separate MLflow run, and saves the best parameters per model to `models/best_weak_params.json`. The default of 5 trials is chosen for reproducibility and educational clarity; production deployments should increase this to 20–50.

### 2.6 Experiment Tracking and Data Versioning

MLOps separates code, data, and experiment state:

- **MLflow on DagsHub** logs parameters, metrics, and artifacts per run.
- **DVC** versions raw CSVs, processed arrays, preprocessor artifacts, and trained models.
- **DVC pipelines** provide staged reproducibility for data preparation, preprocessing, weak-model tuning, final ensemble training, evaluation, and testing.

This mirrors recommendations on hidden technical debt in ML systems (Sculley et al., 2015) and MLOps reproducibility literature (Garg et al., 2021; Kreuzberger et al., 2023).

### 2.7 Reproducibility Engineering and Operational Limits

Reproducibility in clinical ML is difficult because data collection is site-specific, class distributions shift, and hyperparameter search is stochastic. The pipeline addresses this through version-controlled `params.yaml`, fixed seed 42 throughout, DVC-tracked data and artifacts, MLflow-tracked runs, Docker images for consistent inference, pytest coverage for data preparation/preprocessing/model inference/API behaviour, and a documented `.env.example`. The goal is an auditable, reusable pipeline rather than perfect determinism.

The pipeline is intended for production deployment and educational purposes and is **not** intended for clinical use without further validation, safety review, and regulatory compliance. Hospital data is used under its original license; predictions should not replace clinical judgment; the model may exhibit bias across demographic groups and requires fairness analysis before clinical use; clinical deployment requires security hardening, monitoring, scaling, and regulatory compliance.

---

## 3. System Overview

The project follows an experimental, reproducible MLOps design whose central goal is to evaluate whether a stacked ensemble of gradient boosting models can outperform individual classifiers for hospital stay prediction. The system compares the ensemble against its constituent models using cross-validation and held-out test metrics.

At the top level, the architecture comprises a data pipeline for cleaning hospital admission records and creating stratified 80/20 train/test splits, a feature-engineering stage applying PCA and SMOTE, an Optuna tuning stage for LightGBM, XGBoost, and CatBoost, a stacked ensemble stage combining base models with a logistic regression meta-learner, MLflow/DagsHub tracking, DVC versioning, an evaluation suite measuring classification and per-class metrics plus SHAP interpretability, a Dockerized FastAPI inference service exposing prediction and documentation endpoints, an AWS ECR/ECS Fargate deployment with auto-scaling, and pytest coverage across data, model, and API behaviour.

---

## 4. Methodology

### System Context

#### Objective

The objective of this project is to evaluate whether a stacked ensemble of Optuna-tuned LightGBM, XGBoost, and CatBoost models—paired with Principal Component Analysis (PCA) for dimensionality reduction and SMOTE for class balancing—improves multi-class hospital stay prediction over individual baseline models. All experiments are executed under fixed random seeds, versioned data, and tracked runs, and the resulting model is deployed through a reproducible, containerized MLOps stack.

#### System Boundary

The pipeline encompasses hospital admission CSV ingestion, missing-value handling and categorical encoding, stratified train/test splitting, PCA and SMOTE preprocessing, Optuna hyperparameter tuning, stacked ensemble training with a logistic regression meta-learner, MLflow/DagsHub experiment tracking, DVC data versioning, classification and interpretability evaluation, Docker/FastAPI inference serving, and AWS ECS Fargate deployment with auto-scaling. It intentionally excludes clinical validation, regulatory certification, and execution-level clinical decision support.

### 4.1 Core Components and Workflow

The architecture is organized into ten modular components, isolating data preparation, feature engineering, tuning, ensembling, tracking, evaluation, and cloud serving:

* **Data Pipeline:** Cleans raw hospital admission records, resolves missing values, and generates stratified train/test splits.
* **Feature Engineering:** Applies PCA for dimensionality reduction on wide encoded features and SMOTE for minority-class balancing.
* **Optuna Tuning:** Systematically optimizes hyperparameters for LightGBM, XGBoost, and CatBoost using cross-validation objectives.
* **Stacked Ensemble:** Combines out-of-fold predictions from the tuned base models using a logistic regression meta-learner for final predictions.
* **MLflow + DagsHub:** Logs hyperparameters, metrics, trial curves, and serialized artifacts for every experiment run.
* **DVC:** Versions raw datasets, processed NumPy arrays, and trained model artifacts alongside Git.
* **Evaluation Suite:** Computes multi-class accuracy, macro precision, macro recall, macro F1, and macro AUC-ROC metrics.
* **Docker Inference API:** Containerizes and serves the trained stacked ensemble via a FastAPI application.
* **AWS ECS Deployment:** Provisions production serving infrastructure using Amazon ECR and serverless ECS Fargate containers.
* **Tests:** Automated `pytest` coverage validating data preprocessing, model predictions, and API endpoint behavior.

**Key Features:** Stacked ensemble learning with LightGBM, XGBoost, and CatBoost; Optuna hyperparameter optimization with MLflow trial tracking; MLflow with DagsHub integration; DVC dataset and model versioning; PCA dimensionality reduction and SMOTE class balancing; comprehensive classification metrics; Docker multi-stage builds; AWS ECR and ECS Fargate with auto-scaling; and `pytest` integration tests with coverage reporting.

**High-Level Workflow.** Execution follows a strictly reproducible lifecycle from raw CSV ingestion to cloud-hosted inference:

```text
Hospital Admission CSV
        |
        v
DVC-tracked raw data
        |
        v
Prepare & preprocess (PCA + SMOTE) → stratified train/test splits
        |
        v
Optuna tuning (LightGBM, XGBoost, CatBoost)
        |
        v
Stacked ensemble training with logistic regression meta-learner
        |
        v
MLflow tracking + DVC artifacts
        |
        v
Evaluation (accuracy, precision, recall, F1, AUC-ROC)
        |
        v
Dockerized FastAPI inference
        |
        v
AWS ECS Fargate deployment

```

### 4.2 Data Collection and Preprocessing

Data preparation transforms raw hospital admission tables into clean, balanced numerical arrays ready for gradient-boosted tree ensembles:

* **Source:** Hospital admission dataset containing patient demographics, admission details, and length-of-stay categories, stored as `train_data.csv`.
* **Cleaning:** Handles missing values, encodes categorical variables, and normalizes numerical features.
* **Splits:** Partitions the data into `80%` training and `20%` test sets using stratified sampling to preserve class distributions.
* **Format:** Converts processed tabular features and labels into NumPy arrays for efficient model training.
* **Versioning:** Tracks both raw CSV files and processed arrays with DVC.

### 4.3 Model and Training

To maximize predictive accuracy across imbalanced stay-duration categories, the pipeline combines three diverse gradient-boosting families via stacking:

* **Base Models:** LightGBM, XGBoost, and CatBoost.
* **Ensemble Method:** Stacking with a logistic regression meta-learner trained strictly on out-of-fold predictions from the base models to prevent data leakage.
* **Feature Engineering:** PCA retaining `95%` of cumulative variance (`pca_variance = 0.95`) paired with SMOTE for minority-class oversampling.
* **Objective:** Multi-class classification over hospital stay-duration categories.
* **Key Hyperparameters:** `n_trials = 5` (configurable upward to `20–50` for production sweeps), `3`-fold cross-validation, `random_state = 42`, and `pca_variance = 0.95`.
* **Hardware:** CPU-based training by default; GPU acceleration optional for CatBoost.
* **Monitoring:** Training and tuning metrics logged via MLflow; pipeline stage status tracked via DVC.

### 4.4 Experiment Tracking and Versioning

Full auditability across code, data, and hyperparameter sweeps is maintained through declarative configuration and remote tracking:

* **MLflow:** Logs parameters, metrics, and artifacts for every Optuna trial as well as the final stacked model.
* **DagsHub:** Serves as the remote MLflow tracking server enabling centralized experiment comparison and artifact sharing.
* **DVC:** Versions raw datasets, processed NumPy arrays, and trained model artifacts outside the Git object store.
* **Configuration:** Centralizes all pipeline hyperparameters inside `params.yaml`.
* **Optuna Integration:** Records each individual optimization trial as its own nested/separate MLflow run for transparent tuning diagnostics.

### 4.5 Deployment as a Production Artifact

The trained stacked ensemble is packaged as a scalable, containerized web service suited for production cloud hosting:

* **Inference API:** FastAPI service exposing a dedicated prediction endpoint alongside interactive OpenAPI/Swagger documentation.
* **Containerization:** Docker images built with multi-stage builds to minimize final image size and attack surface.
* **Cloud Deployment:** Container images stored in Amazon ECR and executed via serverless AWS ECS Fargate tasks.
* **Auto-scaling:** CPU-based target-tracking scaling policy that adjusts running task counts dynamically with traffic load.
* **Purpose:** Delivers a reproducible, production-ready healthcare stay-duration prediction service.

### 4.6 Hardware Requirements

To reproduce the training, tuning, tracking, and deployment workflow locally or in the cloud, the following environment is required:

* **Compute & Memory:** CPU with at least `4` cores (GPU optional for CatBoost) and `8 GB` RAM minimum (`16 GB` recommended).
* **Core Runtime:** `Python 3.11` or higher.
* **Container & Cloud Tooling:** `Docker 24.0` or higher for container deployment, and AWS CLI configured with active deployment credentials.
* **Tracking & Storage:** A DagsHub account configured for remote MLflow experiment tracking and DVC remote storage.

### 4.7 Evaluation Strategy, Ablations, and Metrics

**Evaluation Strategy.** Held-out test-set evaluation uses overall accuracy, macro precision, macro recall, macro F1, and macro AUC-ROC. Tuning relies on `3`-fold cross-validation, supplemented by per-class confusion-matrix analysis and SHAP feature-importance attributions for interpretability. All evaluation results are saved to `metrics/evaluation.json` and logged to MLflow.

**Experimental Conditions and Ablations.**

* **Baseline:** Individual LightGBM, XGBoost, and CatBoost models trained with default hyperparameters.
* **Main Condition:** Stacked ensemble combining the Optuna-tuned base models.
* **Ablations:** Removing PCA, removing SMOTE, swapping meta-learners (logistic regression versus gradient boosting), and varying the number of Optuna trials (`5`, `20`, `50`).
* **Replication:** Executed across multiple random seeds where compute permits, reported as mean ± standard deviation.

**Metrics Reference.**

* **Accuracy** *(Classification)* — Overall correct predictions divided by total samples.
* **Precision (macro)** *(Classification)* — Unweighted mean of per-class precision scores.
* **Recall (macro)** *(Classification)* — Unweighted mean of per-class recall scores.
* **F1 (macro)** *(Classification)* — Harmonic mean of macro precision and macro recall.
* **AUC-ROC (macro)** *(Classification)* — Macro-averaged one-vs-rest area under the ROC curve.
* **CV macro F1** *(Tuning)* — Cross-validation score used as the Optuna optimization objective.
* **Best trial params** *(Tuning)* — Optimal hyperparameter set discovered for each base model.
* **Meta-learner CV F1** *(Ensemble)* — Cross-validation score of the logistic regression meta-learner on out-of-fold predictions.
* **Precision, Recall, F1** *(Per-class)* — Individual metrics evaluated per stay category (`0–10`, `11–20`, `21–30`, `31+` days).
* **SHAP values** *(Interpretability)* — Feature-importance attributions explaining each individual prediction.

### 4.8 Results Interpretation

Evaluation on the held-out test set yields `accuracy = 0.7850`, `precision_macro = 0.7623`, `recall_macro = 0.7512`, `f1_macro = 0.7567`, and `auc_roc_macro = 0.8912`. Per-class performance is strongest on the `0–10` day class (`precision = 0.81`, `recall = 0.79`, `f1 = 0.80`), followed by `31+` days (`0.78`, `0.76`, `0.77`), `11–20` days (`0.74`, `0.72`, `0.73`), and `21–30` days (`0.71`, `0.70`, `0.70`). During tuning, the best cross-validation macro F1 scores are LightGBM (`0.7512`), XGBoost (`0.7467`), and CatBoost (`0.7490`); the logistic regression meta-learner achieves `0.7634` on out-of-fold predictions.

**Key Engineering Outcomes.**

* **Stacked ensemble improves on individual models:** The logistic regression meta-learner achieves a higher cross-validation macro F1 (`0.7634`) than any individual base model (`0.7512`, `0.7467`, `0.7490`), confirming complementary strengths across the three gradient-boosting families.
* **Optuna tuning is measurable:** Because every trial is logged to MLflow, hyperparameter optimization gains are directly observable and auditable.
* **PCA + SMOTE improve generalisation:** Applied together, they reduce overfitting on the wide one-hot-encoded feature matrix while lifting macro-averaged metrics on imbalanced stay categories.
* **Deployment is reproducible:** MLflow/DagsHub, DVC, Docker, and AWS ECS Fargate form an auditable, end-to-end production path.
* **Ablation surface is documented:** PCA on/off, SMOTE on/off, meta-learner choice, and Optuna trial count are surfaced as tunable engineering knobs for future experimentation.

---

## 5. Repository Structure, Installation, Usage, Configuration, and Reproducibility

### 5.1 Repository Structure

```text
hospital-stay-prediction/
├── .gitignore                   # Git ignore rules
├── dvc.yaml                     # DVC pipeline stages
├── params.yaml                  # Configuration parameters
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Docker build instructions
├── .env.example                 # Environment template
├── README.md                    # Project documentation
├── data/
│   ├── raw/                     # Input data (train_data.csv)
│   └── processed/               # Processed numpy arrays
├── models/                      # Saved models (DVC tracked)
├── metrics/                     # Metrics JSON files (DVC tracked)
├── logs/                        # Pipeline logs
├── src/
│   ├── __init__.py
│   ├── data/                    # Data preparation
│   │   ├── __init__.py
│   │   └── prepare.py
│   ├── features/                # Feature engineering
│   │   ├── __init__.py
│   │   └── preprocess.py
│   ├── models/                  # Training and tuning
│   │   ├── __init__.py
│   │   ├── tune.py
│   │   └── train.py
│   ├── evaluation/              # Metrics calculation
│   │   ├── __init__.py
│   │   └── evaluate.py
│   ├── deployment/              # FastAPI application
│   │   ├── __init__.py
│   │   └── app.py
│   └── utils/                   # MLflow utilities
│       ├── __init__.py
│       └── mlflow_utils.py
├── tests/                       # Pytest suite
│   ├── __init__.py
│   └── test_pipeline.py
└── deployment/                  # AWS deployment scripts
    └── aws_deploy.sh
```

### 5.2 Initial Setup and Data Preparation

**Initial Setup Checklist:**

- Create a DagsHub repository named `hospital-stay-prediction`.
- Clone the repository, create `data/raw`, `data/processed`, `models`, `metrics`, and `logs` directories, and copy `train_data.csv` into `data/raw/`.
- Copy `.env.example` to `.env` and fill DagsHub credentials.
- Install dependencies from `requirements.txt`.
- Initialise DVC and configure the DagsHub DVC remote with basic auth using the DagsHub username and token.
- Verify installation by listing DVC remotes, confirming MLflow initialisation via the MLflow utility helper, and checking `data/raw/`.

**DagsHub and MLflow Configuration:** create a DagsHub repository, generate a write-permission token, export `DAGSHUB_USER`, `DAGSHUB_REPO`, and `DAGSHUB_TOKEN`, optionally persist them to `.env`, update the MLflow utility initialisation routine to authenticate with DagsHub, set the tracking URI to the DagsHub MLflow endpoint, and set the experiment name to `hospital-stay-stacking`. Configure the DVC remote with the DagsHub project URL, basic auth, user, and password, then commit DVC config files.

**Data Preparation:** verify `train_data.csv` in `data/raw/`, add the raw data directory to DVC, commit tracking files, and push data to the DagsHub remote.

**Pipeline Parameters (`params.yaml`):** `data.sample_size = 2000` (`-1` for full dataset), `test_size = 0.2`, `random_state = 42`; `preprocess.pca_variance = 0.95`; `models.n_trials = 5`, `cv = 3`, `random_state = 42`.

### 5.3 Model Experiment: Step-by-Step

**Step 1 — Environment Setup:** create and activate a Python virtual environment, upgrade pip, and install requirements.

**Step 2 — Configure DagsHub and MLflow:** create the DagsHub repository, generate a token, set environment variables, update the MLflow utility initialisation helper with DagsHub credentials and experiment name, and configure the DVC remote with project URL and basic auth.

**Step 3 — Prepare Data:** verify the raw CSV, add raw data to DVC, commit tracking files, and push to remote.

**Step 4 — Configure Pipeline Parameters:** set sample size, test size, seed, PCA variance, Optuna trials, and cross-validation folds in `params.yaml`.

**Step 5 — Run Data Preparation (`dvc repro prepare`):** loads the hospital admission data, handles missing values and encodes categorical variables, splits 80/20, and saves processed parquet files to `data/processed/`. For a 2000-sample run, it produces 1600 train and 400 test samples.

**Step 6 — Run Preprocessing (`dvc repro preprocess`):** applies PCA at 95% variance retention (15 components on the sample), applies SMOTE for class balancing (e.g., balancing [800, 500, 300] to [800, 800, 800]), saves NumPy arrays, and saves the fitted preprocessor pipeline to `models/preprocessor.pkl`.

**Step 7 — Run Hyperparameter Tuning (`dvc repro tune_weak`):** runs Optuna optimization for LightGBM, XGBoost, and CatBoost with 5 trials each, logs every trial to MLflow with parameters and CV scores, and saves best parameters to `models/best_weak_params.json`. Example best macro F1 scores: LightGBM `0.7512`, XGBoost `0.7467`, CatBoost `0.7490`.

**Step 8 — Train Final Stacked Ensemble (`dvc repro train_final`):** loads best parameters, trains all three base models, fits a logistic regression meta-learner (achieving CV macro F1 `0.7634`), saves the stacked ensemble to `models/final_stacking_model.pkl`, and logs metrics to MLflow.

**Step 9 — Evaluate Model (`dvc repro evaluate`):** loads the stacked ensemble and test set, generates predictions, computes classification metrics and per-class metrics, saves metrics to `metrics/evaluation.json`, and logs metrics to MLflow.

**Step 10 — Run Tests (`dvc repro test` or pytest with coverage):** validates data shapes after preprocessing, preprocessor functionality, model prediction capabilities, and API endpoint responses, producing an HTML coverage report.

**Step 11 — View MLflow Dashboard:** launch the local MLflow UI backed by the local SQLite store on port 5000 to inspect parameters, CV and test metrics, artifacts (model files, evaluation JSON, plots), tags, search filters, and side-by-side run comparisons across Optuna trials and final models.

### 5.4 Docker and AWS Deployment

**Docker Deployment:** pull the final model from DVC, build the image as `hospital-stay-predictor:latest`, run the container mapping port 8000 to the host (or a custom host port to container port 8000), and verify the API documentation and prediction endpoints. Standard Docker commands cover listing, stopping, and removing containers and removing the image.

**AWS Deployment:**

- **Setup:** install AWS CLI and configure credentials and region.
- **ECR:** create the `hospital-stay-predictor` repository, authenticate Docker to ECR using the ECR login-password routine, tag the image with the ECR URI, and push to ECR.
- **ECS Fargate:** create the `hospital-stay-cluster` cluster; register the `hospital-stay-task` task definition using `awsvpc` network mode, FARGATE launch type, 512 CPU units, 1024 MB memory, the `ecsTaskExecutionRole`, container port 8000, and environment variables `DAGSHUB_USER` and `DAGSHUB_REPO`; create the `hospital-stay-service` service with desired count 1 and public IP assignment.
- **Access:** list tasks, describe the task to obtain the public IP, and test the prediction endpoint.
- **Auto-scaling (optional):** register the ECS service as a scalable target with minimum 1 and maximum 5 tasks, and define a target-tracking scaling policy on average CPU utilisation at 70%.

### 5.5 API Usage and Testing

- **Swagger Documentation:** accessible locally at `http://localhost:8000/docs` and on AWS at `http://PUBLIC_IP:8000/docs`.
- **Prediction Endpoint (`POST /predict`):** accepts a JSON body with `Hospital_code`, `Hospital_type_code`, `Hospital_region_code`, `Available_Extra_Rooms_in_Hospital`, `Department`, `Ward_Type`, `Bed_Grade`, `Type_of_Admission`, `Severity_of_Illness`, `Visitors_with_Patient`, `Age`, and `Admission_Deposit`, and returns a `stay_category` such as `0-10 days`.
- **Python Client:** POST the same payload with `requests` and print the JSON response.
- **Testing:** run all tests with coverage and HTML reporting via pytest, run specific data or model or API tests, and perform a quick sample check by loading the saved preprocessor pipeline to confirm it loads successfully.

### 5.6 Environment Variables, Monitoring, and Troubleshooting

**Environment Variables (`.env`):** DagsHub user, repository, token, and MLflow tracking URI; AWS access key ID, secret access key, and default region; local model path, data path, and output path; MLflow experiment name.

**Monitoring and Logging:**

- **Tuning metrics:** `macro_f1` per Optuna trial and trial parameters.
- **Training metrics:** cross-validation macro F1 for final base models and meta-learner cross-validation macro F1.
- **Evaluation metrics:** accuracy, macro precision, macro recall, macro F1, macro AUC-ROC.
- **Dashboards:** local MLflow UI on port 5000 and DagsHub experiments page; DVC commands for pipeline DAG, status, metrics, and plots.

**Troubleshooting:** reconfigure the DVC remote and test pull for DagsHub authentication issues; switch to local file tracking or create a new experiment for MLflow permission issues; reduce sample size or Optuna trials for out-of-memory errors; verify CSV existence and encoding and lower sample size for data loading issues; install Docker and add the user to the Docker group for Docker issues; inspect CloudWatch log groups and task descriptions for ECS startup failures.

### 5.7 Reproducibility

Reproducibility is enforced through version-controlled `params.yaml`, fixed `random_state = 42`, DVC-tracked raw data, processed arrays, preprocessor artifacts, and models, MLflow-tracked runs for every Optuna trial and final model, Docker images for consistent inference, pytest coverage across data processing, model loading, and API behaviour, and documented environment variables in `.env.example`. Every pipeline stage can be re-run via DVC reproduction commands or direct module execution, making the experiment auditable and reusable across machines and clinical sites.

---

## 6. Ethics, Limitations, and Intended Use

**Intended Scope:** production deployment and educational purposes, demonstrating how a stacked gradient-boosting ensemble can be trained, evaluated, packaged, and deployed with MLOps discipline. It is **not** intended for clinical use without further validation, safety review, and regulatory compliance.

**Ethical and Clinical Considerations:**

- Hospital data is used under its original license; verify terms before redistribution.
- Predictions should not replace clinical judgment.
- The model may exhibit bias across demographic groups; fairness analysis is recommended before clinical use.
- Do not deploy in high-stakes clinical settings without further validation, safety review, and regulatory compliance.

**Technical Limitations:**

- Accuracy depends on data quality and representativeness.
- Stacked ensemble increases inference latency compared to single models.
- Optuna trials default to 5; increase for production.
- AWS ECS deployment is for demonstration; production requires security hardening.
- Hospital data may contain biases and outdated patterns.

---

## 7. References

1. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
2. Ke, G., et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
3. Prokhorenkova, L., et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS.
4. Wolpert, D. H. (1992). *Stacked Generalization.* Neural Networks.
5. Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.
6. Jolliffe, I. T., & Cadima, J. (2016). *Principal Component Analysis: A Review and Recent Developments.* Philosophical Transactions of the Royal Society A.
7. Akiba, T., et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework.* KDD.
8. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
9. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
10. Sculley, D., et al. (2015). *Hidden Technical Debt in Machine Learning Systems.* NeurIPS.
11. Garg, S., et al. (2021). *MLOps: Continuous Delivery and Automation Pipelines in Machine Learning.* arXiv:2105.06417.
12. Kreuzberger, D., et al. (2023). *Machine Learning Operations (MLOps): Overview, Definition, and Architecture.* IEEE Access.
13. McKinney, W. (2010). *Data Structures for Statistical Computing in Python.* SciPy.

Additional resources: LightGBM, XGBoost, and CatBoost documentation; MLflow and DagsHub documentation; DVC documentation; FastAPI, Docker, and AWS ECS documentation; Optuna documentation.

---

## 8. License

Provided for production and educational purposes. See `LICENSE` for the full text.

For clinical deployment, ensure proper security, monitoring, scaling, and regulatory compliance configurations. If you fork this repository, preserve the **Engineering Considerations and Limitations** section verbatim.

---

## About

This repository is a comprehensive MLOps pipeline for predicting hospital stay duration using stacked ensemble learning with LightGBM, XGBoost, and CatBoost. It covers the full lifecycle of a machine learning experiment — data ingestion, feature engineering, hyperparameter optimization, ensemble training, experiment tracking, data versioning, evaluation, and cloud deployment — with a focus on reproducibility, observability, and deployability.

It is maintained as a reproducible production-engineering artefact intended to support stacked ensemble engineering on imbalanced tabular classification problems, MLOps toolchain evaluation using MLflow, DagsHub, Optuna, and DVC, reproducible healthcare ML research with clear ablation surfaces for feature engineering and model architecture, and educational use as a working codebase demonstrating full-lifecycle ML engineering. It demonstrates full-lifecycle systems thinking — data versioning, feature engineering, ensemble modelling, evaluation, deployment, and monitoring — with direct applicability to MLOps engineering, healthcare ML, and production ML engineering roles.
