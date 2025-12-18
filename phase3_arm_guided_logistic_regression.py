# ============================================================
# Phase 3: ARM-Guided Logistic Regression Enhancement
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score,
    adjusted_rand_score, normalized_mutual_info_score
)

# ============================================================
# 1. Load Phase 1 Checkpoint
# ============================================================

df = pd.read_csv("phase1_results_checkpoint.csv")

X = df.drop(columns=[
    "output", "log_pred", "log_prob",
    "cluster", "case_type"
])
y = df["output"]

# ============================================================
# 2. Recreate Discretized Features Needed for Rules
# ============================================================

df["chol_bin"] = pd.cut(
    df["chol"],
    bins=[0, 200, 240, np.inf],
    labels=[0, 1, 2]
)

df["oldpeak_bin"] = pd.qcut(
    df["oldpeak"],
    q=3,
    labels=[0, 1, 2],
    duplicates="drop"
)

# ============================================================
# 3. ARM-Derived Rule Indicators (from Phase 2)
# ============================================================

# Rule 1: oldpeak low
df["rule_oldpeak_low"] = (df["oldpeak_bin"] == 0).astype(int)

# Rule 2: oldpeak low AND thall = 2
df["rule_oldpeak_low_thall2"] = (
    (df["oldpeak_bin"] == 0) &
    (df["thall"] == 2)
).astype(int)

# Rule 3: oldpeak low AND male
df["rule_oldpeak_low_male"] = (
    (df["oldpeak_bin"] == 0) &
    (df["sex"] == 1)
).astype(int)

# Add rule features to X
X_augmented = pd.concat([
    X,
    df[
        [
            "rule_oldpeak_low",
            "rule_oldpeak_low_thall2",
            "rule_oldpeak_low_male"
        ]
    ]
], axis=1)

# ============================================================
# 4. Train-Test Split (Same Strategy)
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_augmented, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ============================================================
# 5. Logistic Regression (Baseline vs ARM-Enhanced)
# ============================================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000))
])

param_grid = {
    "clf__C": [0.01, 0.1, 1, 10]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1",
    cv=5
)

grid.fit(X_train, y_train)
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

# ============================================================
# 6. Evaluation
# ============================================================

print("\n========== ARM-GUIDED LOGISTIC REGRESSION ==========")
print("Best parameters:", grid.best_params_)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))
print("ARI:", adjusted_rand_score(y_test, y_pred))
print("NMI:", normalized_mutual_info_score(y_test, y_pred))

# ============================================================
# 7. Rule Feature Importance (Coefficient Inspection)
# ============================================================

coefs = pd.Series(
    best_model.named_steps["clf"].coef_[0],
    index=X_augmented.columns
)

print("\nRule Feature Coefficients:")
print(coefs[coefs.index.str.contains("rule_")])


# Evaluate ARM-guided model on original disagreement cases
disagree_idx = df["case_type"] == "Disagreement"

X_disagree = X_augmented[disagree_idx]
y_disagree = y[disagree_idx]

y_pred_disagree = best_model.predict(X_disagree)

print("\nARM-guided model on disagreement cases:")
print("Accuracy:", accuracy_score(y_disagree, y_pred_disagree))
print("Recall:", recall_score(y_disagree, y_pred_disagree))
print("F1:", f1_score(y_disagree, y_pred_disagree))

# 
# ========== ARM-GUIDED LOGISTIC REGRESSION ==========
# Best parameters: {'clf__C': 0.1}
# Accuracy: 0.7582417582417582
# Recall: 0.84
# F1-score: 0.7924528301886793
# ARI: 0.25864674207955923
# NMI: 0.1999933915838307

# Rule Feature Coefficients:
# rule_oldpeak_low          -0.018067
# rule_oldpeak_low_thall2    0.106495
# rule_oldpeak_low_male     -0.121081
# dtype: float64