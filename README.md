# Infrared Fever Detection — End-to-End Machine Learning Pipeline

An end-to-end supervised machine learning project that predicts oral temperature and detects fever from infrared thermography measurements. The pipeline covers both a **regression task** (predicting continuous temperature in °C) and a **classification task** (binary fever detection), benchmarking linear models, tree ensembles, gradient boosting, neural networks, and XGBoost against each other with rigorous evaluation.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Problem Formulation](#problem-formulation)
- [Pipeline](#pipeline)
- [Models](#models)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [References](#references)

---

## Overview

Non-contact infrared thermometers measure skin temperature at convenient sites (e.g., forehead, canthi) and convert readings to estimated oral temperature. This project applies supervised machine learning to the same problem: given thermal image-derived temperature readings and demographic metadata, predict the oral temperature directly measured in both fast mode and monitor mode, and determine whether the subject has a clinically significant fever (≥ 37.5 °C).

The study follows a structured end-to-end workflow, with careful attention to class imbalance, threshold tuning, and model interpretability via SHAP analysis.

---

## Dataset

**Infrared Thermography Temperature Dataset**  
UCI Machine Learning Repository — ID 925

| Property | Value |
|----------|-------|
| Instances | 1,020 |
| Input features | 33 |
| Targets | `aveOralF` (fast mode), `aveOralM` (monitor mode) |
| Source | [UCI ML Repository](https://archive.uci.edu/dataset/925/infrared+thermography+temperature+dataset) |

Features include accelerometer/thermal readings from infrared images (perioral, canthi, forehead, maximum face temperature, etc.) alongside demographic variables: gender, age group, and ethnicity. The dataset is loaded directly via the `ucimlrepo` Python package — no manual download required.

---

## Problem Formulation

### Regression Tasks
- **Target 1:** `aveOralF` — oral temperature in fast measurement mode (°C)
- **Target 2:** `aveOralM` — oral temperature in monitor measurement mode (°C)

Evaluation: RMSE, MAE, R²

### Classification Tasks
Fever is defined as an oral temperature ≥ 37.5 °C. Two binary labels are derived:
- **fever_F:** fever status relative to `aveOralF` — 65 positive cases (~6.4%)
- **fever_M:** fever status relative to `aveOralM` — 111 positive cases (~10.9%)

Both tasks are **class-imbalanced**. Because a false negative (missed fever) carries greater clinical risk than a false positive, **Recall and F1-score** are prioritised over plain accuracy. Evaluation: Accuracy, Precision, Recall, F1, ROC AUC, PR AUC, threshold-tuned F1.

---

## Pipeline

```
Data loading (ucimlrepo)
    ↓
EDA — target distributions, demographic composition, correlation heatmap
    ↓
Data cleaning — median imputation for missing Distance values
    ↓
Feature engineering — fever label creation (≥ 37.5 °C threshold)
    ↓
Train / test split — 80/20, stratified on fever_F
    ↓
Preprocessing — StandardScaler (numeric) + OneHotEncoder (categorical)
    ↓
Model training — see Models section
    ↓
Hyperparameter tuning — RandomizedSearchCV (3-fold CV)
    ↓
Threshold optimisation — F1-maximising threshold search for classifiers
    ↓
Evaluation — full metric tables, ROC & PR curves
    ↓
Interpretation — RF feature importance + SHAP for XGBoost
```

---

## Models

### Regression

| Model | Notes |
|-------|-------|
| Linear Regression | Baseline; interpretable via coefficients |
| Random Forest Regressor | Tuned via RandomizedSearchCV |
| Gradient Boosting Regressor | Tuned via RandomizedSearchCV |
| XGBoost Regressor | MSc requirement; tuned via RandomizedSearchCV |
| MLP Regressor | Neural network baseline |

### Classification

| Model | Notes |
|-------|-------|
| Logistic Regression | `class_weight="balanced"`; interpretable |
| Random Forest Classifier | Tuned; feature importance available |
| Gradient Boosting Classifier | Tuned; threshold-optimised |
| XGBoost Classifier | Tuned via RandomizedSearchCV; SHAP analysis applied |
| MLP Classifier | Neural network baseline |

---

## Results

### Regression — aveOralF (test set)

| Model | RMSE | R² |
|-------|------|----|
| Linear Regression | 0.239 | 0.645 |
| **Random Forest** | **0.224** | **0.690** |
| Gradient Boosting | 0.231 | 0.670 |
| XGBoost | 0.228 | 0.679 |
| MLP | 0.473 | −0.389 |

### Classification — fever_F & fever_M (final models)

| Task | Final Model | F1 | Recall | ROC AUC |
|------|-------------|----|--------|---------|
| fever_F | GradientBoostingClassifier + tuned threshold | 0.72 | — | — |
| fever_M | RandomForestClassifier | 0.81–0.82 | — | — |

Tree-based ensembles dominated both tasks. Key thermal features driving predictions: `canthi4Max1`, `T_Max1`, `T_RC1`, `T_OR1`, `T_OR_Max1` — confirmed by both RF feature importance and SHAP analysis.

---

## Repository Structure

```
infrared-fever-detection/
├── notebook.ipynb      # Full pipeline: EDA → preprocessing → modelling → evaluation → SHAP
└── README.md           # This file
```

The dataset is fetched automatically via `ucimlrepo` at runtime — no local data file needed.

---

## Requirements

```
python >= 3.8
pandas
numpy
scikit-learn
xgboost
shap
matplotlib
seaborn
ucimlrepo
```

Install all dependencies:

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn ucimlrepo
```

---

## Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/infrared-fever-detection.git
   cd infrared-fever-detection
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn ucimlrepo
   ```

3. Open and run the notebook:
   ```bash
   jupyter notebook notebook.ipynb
   ```

The dataset downloads automatically on first run via `ucimlrepo`. Run all cells top-to-bottom for full reproduction.

---

## References

1. Wang, Q., Zhou, Y., Ghassemi, P., McBride, D., Casamento, J., & Pfefer, T. (2022). Infrared thermography for measuring elevated body temperature: clinical accuracy, calibration, and evaluation. *Sensors*, 22(1), 215. https://doi.org/10.3390/s22010215

2. UCI ML Repository — Infrared Thermography Temperature Dataset: https://archive.uci.edu/dataset/925

3. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*. https://shap.readthedocs.io/en/latest/

4. Molnar, C. (2022). *Interpretable Machine Learning* (2nd ed.). https://christophm.github.io/interpretable-ml-book/
