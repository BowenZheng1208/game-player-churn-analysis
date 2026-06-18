# 🎮 Game Player Churn Analysis

An end-to-end machine learning project for understanding player engagement and churn behavior using supervised and unsupervised learning techniques.

---

## 📌 Project Overview

Player churn is one of the most important challenges in online gaming.

Instead of directly predicting churn, this project first predicts player engagement levels (Low / Medium / High) and then derives churn labels from engagement, providing a more interpretable framework for churn analysis.

The project combines:

- Supervised Learning
- Churn Prediction
- Behavioral Clustering
- Cluster-specific Analysis
- Feature Importance Interpretation

The complete project report is included in this repository.

---

## 🚀 Features

### 1. Engagement Prediction

Predict player engagement using multiple machine learning models:

- Random Forest
- Gradient Boosting
- LightGBM
- CatBoost

Evaluation metrics:

- Accuracy
- ROC-AUC
- PR-AUC
- Confusion Matrix

Best model:

| Model | Accuracy | ROC-AUC |
|------------|------------|------------|
| CatBoost | **92.13%** | **0.9464** |

---

### 2. Churn Prediction

Two engagement-based churn definitions are explored:

- Drop-Medium
- Medium-to-0

Performance comparison shows that defining churn as **Low Engagement** provides a much cleaner decision boundary.

Best result:

| Metric | Score |
|----------------|------------|
| Accuracy | **93.6%** |
| ROC-AUC | **0.964** |
| PR-AUC | **0.955** |

---

### 3. Behavioral Clustering

Players are segmented using:

- K-Means
- UMAP visualization

Behavioral features include:

- Sessions per Week
- Average Session Duration
- Play Time
- Player Level
- Achievements Unlocked

The clustering analysis identifies high-risk player groups with significantly different churn behaviors.

---

## 📊 Project Pipeline

```

Raw Data
↓

Data Cleaning & Feature Engineering
↓

Engagement Prediction
↓

Churn Label Generation
↓

Churn Prediction
↓

Behavioral Clustering
↓

Cluster-specific Analysis

```

---

## 🛠 Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- LightGBM
- CatBoost
- matplotlib
- seaborn
- UMAP

---

## 📁 Repository Structure

```

game-player-churn-analysis/

│

├── README.md

├── report/

│ └── CS680\_Project.pdf

├── notebooks/

│ └── analysis.ipynb

├── figures/

│ ├── engagement\_confusion\_matrix.png

│ ├── feature\_importance.png

│ ├── roc\_curve.png

│ └── cluster\_umap.png

└── src/

├── preprocessing.py

├── engagement\_model.py

├── churn\_prediction.py

└── clustering.py

```

---

## 📈 Key Findings

- Player engagement can be predicted with over **92% accuracy**.
- Defining churn as **Low Engagement** produces significantly better predictive performance than treating Medium Engagement as non-churn.
- High-risk behavioral clusters exhibit much stronger churn signals than stable player groups.
- Engagement-first modeling provides a more interpretable understanding of player churn.

---

## 📄 Report

The complete project report is available in this repository.

Project developed for **CS680, University of Waterloo**. :contentReference[oaicite:0]{index=0}

---

## 👤 Author

**Bowen Zheng**

Master of Data Science and Artificial Intelligence

University of Waterloo

GitHub: https://github.com/BowenZheng1208
