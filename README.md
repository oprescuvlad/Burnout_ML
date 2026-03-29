Overview
This project uses a labeled dataset of 500 employees to train and evaluate two classification models.
The target variable is high_stress_risk — a binary label where 1 indicates high burnout risk and 0 indicates safe.
---
Dataset
| File | Description |
|---|---|
| burnout_dataset.csv | Main dataset — 500 rows, 28 features |
| data_dictionary.csv | Column descriptions and data types |

Features include: work hours, overtime, sleep quality, task load, manager support, harassment incidents, caffeine intake, and more.
---
Project Structure
PHASE 1 — Load & Explore Data
PHASE 2 — Prepare Data (split + scale)
PHASE 3 — Build & Train Models (Pipeline)
PHASE 4 — Evaluate Models
PHASE 5 — Visualizations

---
Models
Both models are wrapped in a sklearn Pipeline with StandardScaler:
| Model | Accuracy |
|---|---|
| Logistic Regression | ~80% |
| Random Forest | ~72% |
--
Visualizations
The project generates 5 pop-up charts at runtime:
Class Distribution — Safe vs Burnout count (green/red)
Correlation Heatmap — Feature relationships across all 28 columns
Confusion Matrix — Logistic Regression — Prediction accuracy breakdown
Confusion Matrix — Random Forest — Prediction accuracy breakdown
Feature Importance — Top predictive features from Random Forest (green = above average importance)
---
How to Run
python burnout_classifier.py

Make sure burnout_dataset.csv and data_dictionary.csv are in the same directory as the script.
---
Key Concepts Used
Binary Classification
Train/Test Split (80/20)
StandardScaler normalization
sklearn Pipeline
Confusion Matrix interpretation
ROC AUC Score
Feature Importance analysis
