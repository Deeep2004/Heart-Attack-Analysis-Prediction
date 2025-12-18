# ============================================================
# Phase 1: Unified Comparison of Supervised & Unsupervised Learning
# ============================================================

import numpy as np
import pandas as pd
from collections import Counter

# -------------------------------
# Preprocessing & Models
# -------------------------------
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

# -------------------------------
# Evaluation Metrics
# -------------------------------
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

# ============================================================
# Utility: Purity Score
# ============================================================

def purity_score(y_true, y_pred):
    contingency = pd.crosstab(y_pred, y_true)
    return np.sum(np.amax(contingency.values, axis=1)) / np.sum(contingency.values)

# ============================================================
# Load Data
# ============================================================

df = pd.read_csv("heart.csv")

X = df.drop(columns=["output"])
y = df["output"]

# ============================================================
# Train-Test Split (Supervised)
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ============================================================
# CLASSIFICATION (Tuned)
# ============================================================

print("\n========== SUPERVISED LEARNING ==========")

results = []

# ---- Logistic Regression ----
log_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000))
])

log_grid = GridSearchCV(
    log_pipeline,
    {"clf__C": [0.01, 0.1, 1, 10]},
    scoring="f1",
    cv=5
)

log_grid.fit(X_train, y_train)
log_best = log_grid.best_estimator_
y_pred_log = log_best.predict(X_test)

results.append({
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(y_test, y_pred_log),
    "Recall": recall_score(y_test, y_pred_log),
    "F1": f1_score(y_test, y_pred_log),
    "ARI": adjusted_rand_score(y_test, y_pred_log),
    "NMI": normalized_mutual_info_score(y_test, y_pred_log),
    "Purity": purity_score(y_test, y_pred_log)
})

# ---- Decision Tree ----
tree_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", DecisionTreeClassifier(random_state=42))
])

tree_grid = GridSearchCV(
    tree_pipeline,
    {
        "clf__max_depth": [3, 5, 7, None],
        "clf__min_samples_split": [2, 5, 10]
    },
    scoring="f1",
    cv=5
)

tree_grid.fit(X_train, y_train)
tree_best = tree_grid.best_estimator_
y_pred_tree = tree_best.predict(X_test)

results.append({
    "Model": "Decision Tree",
    "Accuracy": accuracy_score(y_test, y_pred_tree),
    "Recall": recall_score(y_test, y_pred_tree),
    "F1": f1_score(y_test, y_pred_tree),
    "ARI": adjusted_rand_score(y_test, y_pred_tree),
    "NMI": normalized_mutual_info_score(y_test, y_pred_tree),
    "Purity": purity_score(y_test, y_pred_tree)
})

# ============================================================
# CLUSTERING (Fully Unsupervised)
# ============================================================

print("\n========== UNSUPERVISED LEARNING ==========")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---- K-Means: choose k by silhouette ----
best_k, best_sil = None, -1
for k in range(2, 8):
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    if score > best_sil:
        best_sil, best_k = score, k

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
k_labels = kmeans.fit_predict(X_scaled)

results.append({
    "Model": f"K-Means (k={best_k})",
    "Accuracy": None,
    "Recall": None,
    "F1": None,
    "ARI": adjusted_rand_score(y, k_labels),
    "NMI": normalized_mutual_info_score(y, k_labels),
    "Purity": purity_score(y, k_labels)
})

# ---- Hierarchical ----
hier = AgglomerativeClustering(n_clusters=best_k)
h_labels = hier.fit_predict(X_scaled)

results.append({
    "Model": "Hierarchical",
    "Accuracy": None,
    "Recall": None,
    "F1": None,
    "ARI": adjusted_rand_score(y, h_labels),
    "NMI": normalized_mutual_info_score(y, h_labels),
    "Purity": purity_score(y, h_labels)
})

# ---- DBSCAN ----
db = DBSCAN(eps=1.5, min_samples=5)
db_labels = db.fit_predict(X_scaled)

results.append({
    "Model": "DBSCAN",
    "Accuracy": None,
    "Recall": None,
    "F1": None,
    "ARI": adjusted_rand_score(y, db_labels),
    "NMI": normalized_mutual_info_score(y, db_labels),
    "Purity": purity_score(y, db_labels)
})

# ============================================================
# Unified Comparison Table
# ============================================================

results_df = pd.DataFrame(results)
print("\n========== UNIFIED COMPARISON ==========")
print(results_df)

# ============================================================
# Disagreement Analysis Example (Classifier vs K-Means)
# ============================================================

print("\n========== DISAGREEMENT ANALYSIS ==========")

df_analysis = df.copy()
df_analysis["log_pred"] = log_best.predict(X)
df_analysis["cluster"] = k_labels

df_analysis["case_type"] = np.where(
    (df_analysis["log_pred"] == df_analysis["output"]) &
    (df_analysis["cluster"] == df_analysis["output"]),
    "Agreement",
    "Disagreement"
)

print(df_analysis["case_type"].value_counts())

print("\n========== PHASE 1 COMPLETE ==========")

# ============================================================
# Deep Disagreement Case Analysis
# ============================================================

print("\n========== DEEP DISAGREEMENT ANALYSIS ==========")

# Separate groups
agreement_df = df_analysis[df_analysis["case_type"] == "Agreement"]
disagreement_df = df_analysis[df_analysis["case_type"] == "Disagreement"]

print(f"Agreement cases: {len(agreement_df)}")
print(f"Disagreement cases: {len(disagreement_df)}")

# ------------------------------------------------------------
# 1. Feature Distribution Comparison (Numerical Features)
# ------------------------------------------------------------

numerical_features = [
    "age", "trtbps", "chol", "thalachh", "oldpeak"
]

summary_stats = []

for feature in numerical_features:
    summary_stats.append({
        "Feature": feature,
        "Agreement_Mean": agreement_df[feature].mean(),
        "Disagreement_Mean": disagreement_df[feature].mean(),
        "Agreement_Std": agreement_df[feature].std(),
        "Disagreement_Std": disagreement_df[feature].std(),
        "Mean_Difference": disagreement_df[feature].mean() - agreement_df[feature].mean()
    })

summary_df = pd.DataFrame(summary_stats)
print("\nNumerical Feature Comparison:")
print(summary_df.round(3))

# ------------------------------------------------------------
# 2. Categorical Feature Frequency Comparison
# ------------------------------------------------------------

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exng", "slp", "caa", "thall"
]

for feature in categorical_features:
    print(f"\nFeature: {feature}")
    print("Agreement distribution:")
    print(agreement_df[feature].value_counts(normalize=True).round(3))
    print("Disagreement distribution:")
    print(disagreement_df[feature].value_counts(normalize=True).round(3))

# ------------------------------------------------------------
# 3. Borderline Analysis (Distance to Classifier Boundary)
# ------------------------------------------------------------

# Logistic Regression probability
log_probs = log_best.predict_proba(X)[:, 1]
df_analysis["log_prob"] = log_probs

agreement_probs = df_analysis[df_analysis["case_type"] == "Agreement"]["log_prob"]
disagreement_probs = df_analysis[df_analysis["case_type"] == "Disagreement"]["log_prob"]

print("\nPrediction Confidence (Logistic Regression):")
print(f"Agreement mean probability: {agreement_probs.mean():.3f}")
print(f"Disagreement mean probability: {disagreement_probs.mean():.3f}")

# ------------------------------------------------------------
# 4. Optional: Simple Threshold-based Borderline Count
# ------------------------------------------------------------

borderline = df_analysis[
    (df_analysis["log_prob"] > 0.4) &
    (df_analysis["log_prob"] < 0.6)
]

print(f"\nBorderline probability cases (0.4–0.6): {len(borderline)}")
print("Borderline cases breakdown:")
print(borderline["case_type"].value_counts())

# ============================================================
# Save Phase 1 Results for Phase 2 ARM
# ============================================================

checkpoint_df = df.copy()
checkpoint_df["log_pred"] = log_best.predict(X)
checkpoint_df["log_prob"] = log_best.predict_proba(X)[:, 1]
checkpoint_df["cluster"] = k_labels
checkpoint_df["case_type"] = df_analysis["case_type"]

checkpoint_df.to_csv("phase1_results_checkpoint.csv", index=False)

print("\nPhase 1 checkpoint saved: phase1_results_checkpoint.csv")


# ========== UNIFIED COMPARISON ==========
#                  Model  Accuracy  Recall        F1       ARI       NMI    Purity
# 0  Logistic Regression  0.802198    0.92  0.836364  0.358314  0.299384  0.802198
# 1        Decision Tree  0.780220    0.86  0.811321  0.306507  0.239697  0.780220
# 2        K-Means (k=2)       NaN     NaN       NaN  0.386796  0.323412  0.811881
# 3         Hierarchical       NaN     NaN       NaN  0.245468  0.197896  0.749175
# 4               DBSCAN       NaN     NaN       NaN -0.004488  0.086739  0.564356

# ========== DISAGREEMENT ANALYSIS ==========
# case_type
# Agreement       241
# Disagreement     62
# Name: count, dtype: int64

# ========== PHASE 1 COMPLETE ==========

# ========== DEEP DISAGREEMENT ANALYSIS ==========
# Agreement cases: 241
# Disagreement cases: 62

# Numerical Feature Comparison:
#     Feature  Agreement_Mean  Disagreement_Mean  Agreement_Std  Disagreement_Std  Mean_Difference
# 0       age          54.124             55.306          9.301             8.180            1.182
# 1    trtbps         131.913            130.500         17.147            19.088           -1.413
# 2      chol         247.689            240.726         54.504            39.659           -6.963
# 3  thalachh         149.129            151.661         23.935            18.391            2.533
# 4   oldpeak           1.069              0.924          1.172             1.121           -0.145

# Feature: sex
# Agreement distribution:
# sex
# 1    0.639
# 0    0.361
# Name: proportion, dtype: float64
# Disagreement distribution:
# sex
# 1    0.855
# 0    0.145
# Name: proportion, dtype: float64

# Feature: cp
# Agreement distribution:
# cp
# 0    0.473
# 2    0.299
# 1    0.170
# 3    0.058
# Name: proportion, dtype: float64
# Disagreement distribution:
# cp
# 0    0.468
# 2    0.242
# 3    0.145
# 1    0.145
# Name: proportion, dtype: float64

# Feature: fbs
# Agreement distribution:
# fbs
# 0    0.842
# 1    0.158
# Name: proportion, dtype: float64
# Disagreement distribution:
# fbs
# 0    0.887
# 1    0.113
# Name: proportion, dtype: float64

# Feature: restecg
# Agreement distribution:
# restecg
# 1    0.494
# 0    0.490
# 2    0.017
# Name: proportion, dtype: float64
# Disagreement distribution:
# restecg
# 1    0.532
# 0    0.468
# Name: proportion, dtype: float64

# Feature: exng
# Agreement distribution:
# exng
# 0    0.656
# 1    0.344
# Name: proportion, dtype: float64
# Disagreement distribution:
# exng
# 0    0.742
# 1    0.258
# Name: proportion, dtype: float64

# Feature: slp
# Agreement distribution:
# slp
# 2    0.469
# 1    0.456
# 0    0.075
# Name: proportion, dtype: float64
# Disagreement distribution:
# slp
# 1    0.484
# 2    0.468
# 0    0.048
# Name: proportion, dtype: float64

# Feature: caa
# Agreement distribution:
# caa
# 0    0.593
# 1    0.195
# 2    0.124
# 3    0.071
# 4    0.017
# Name: proportion, dtype: float64
# Disagreement distribution:
# caa
# 0    0.516
# 1    0.290
# 2    0.129
# 3    0.048
# 4    0.016
# Name: proportion, dtype: float64

# Feature: thall
# Agreement distribution:
# thall
# 2    0.585
# 3    0.353
# 1    0.058
# 0    0.004
# Name: proportion, dtype: float64
# Disagreement distribution:
# thall
# 3    0.516
# 2    0.403
# 1    0.065
# 0    0.016
# Name: proportion, dtype: float64

# Prediction Confidence (Logistic Regression):
# Agreement mean probability: 0.545
# Disagreement mean probability: 0.549

# Borderline probability cases (0.4–0.6): 69
# Borderline cases breakdown:
# case_type
# Disagreement    36
# Agreement       33
# Name: count, dtype: int64

# Phase 1 checkpoint saved: phase1_results_checkpoint.csv