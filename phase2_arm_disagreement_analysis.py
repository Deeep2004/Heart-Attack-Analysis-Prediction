# ============================================================
# Phase 2: Association Rule Mining on Disagreement Cases
# ============================================================

import pandas as pd
import numpy as np

from mlxtend.frequent_patterns import apriori, association_rules

# ============================================================
# 1. Load Phase 1 Checkpoint
# ============================================================

df = pd.read_csv("phase1_results_checkpoint.csv")

# Focus on disagreement cases only
disagree_df = df[df["case_type"] == "Disagreement"].copy()

print("\n========== PHASE 2: ARM ON DISAGREEMENT CASES ==========")
print(f"Total disagreement cases: {len(disagree_df)}")

# ============================================================
# 2. Feature Selection for ARM
# ============================================================

selected_features = [
    "sex",       # categorical
    "cp",        # categorical
    "thall",     # categorical
    "chol",      # numerical
    "oldpeak",   # numerical
    "output"     # target for interpretation
]

arm_df = disagree_df[selected_features].copy()

# ============================================================
# 3. Discretization (Hybrid Strategy)
# ============================================================

# --- A. Simple / Clinical Binning ---
# Cholesterol (mg/dl)
arm_df["chol_bin"] = pd.cut(
    arm_df["chol"],
    bins=[0, 200, 240, np.inf],
    labels=["chol_normal", "chol_borderline", "chol_high"]
)

# --- B. Quantile-based Binning (Borderline-sensitive) ---
arm_df["oldpeak_bin"] = pd.qcut(
    arm_df["oldpeak"],
    q=3,
    labels=["oldpeak_low", "oldpeak_mid", "oldpeak_high"],
    duplicates="drop"
)

# Convert categorical values into readable tokens
arm_df["sex"] = arm_df["sex"].map({0: "sex_female", 1: "sex_male"})
arm_df["cp"] = arm_df["cp"].astype(str).apply(lambda x: "cp_" + x)
arm_df["thall"] = arm_df["thall"].astype(str).apply(lambda x: "thall_" + x)
arm_df["output"] = arm_df["output"].map({0: "no_disease", 1: "disease"})

arm_df = arm_df.drop(columns=["chol", "oldpeak"])

print("\nDiscretized ARM dataset preview:")
print(arm_df.head())

# ============================================================
# 4. Transaction Encoding (One-Hot)
# ============================================================

transactions = pd.get_dummies(arm_df)

print(f"\nTotal ARM items: {transactions.shape[1]}")

# ============================================================
# 5. Apriori Frequent Itemset Mining
# ============================================================

frequent_itemsets = apriori(
    transactions,
    min_support=0.15,
    use_colnames=True
)

print(f"\nFrequent itemsets discovered: {len(frequent_itemsets)}")

# ============================================================
# 6. Association Rule Generation
# ============================================================

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.6
)

# Focus on meaningful rules
rules = rules[
    (rules["lift"] > 1.2) &
    (rules["confidence"] > 0.6)
].sort_values(by="lift", ascending=False)

# ============================================================
# 7. Separate Risk vs Protective Rules
# ============================================================

risk_rules = rules[
    rules["consequents"].astype(str).str.contains("disease")
]

protective_rules = rules[
    rules["consequents"].astype(str).str.contains("no_disease")
]

print("\n========== HIGH-RISK RULES ==========")
print(
    risk_rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(10)
)

print("\n========== PROTECTIVE RULES ==========")
print(
    protective_rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(10)
)

# ============================================================
# 8. Save ARM Results
# ============================================================

rules.to_csv("phase2_arm_disagreement_rules.csv", index=False)

print("\nARM rules saved to: phase2_arm_disagreement_rules.csv")
print("\n========== PHASE 2 COMPLETE ==========")


#                                        antecedents                        consequents   support  confidence      lift
# 93         (oldpeak_bin_oldpeak_low, sex_sex_male)       (output_no_disease, cp_cp_0)  0.161290    0.625000  1.845238
# 72                       (oldpeak_bin_oldpeak_low)       (output_no_disease, cp_cp_0)  0.209677    0.619048  1.827664
# 75        (oldpeak_bin_oldpeak_low, thall_thall_2)                (output_no_disease)  0.193548    1.000000  1.319149
# 83   (chol_bin_chol_high, oldpeak_bin_oldpeak_low)                (output_no_disease)  0.177419    1.000000  1.319149
# 22                       (oldpeak_bin_oldpeak_low)                (output_no_disease)  0.322581    0.952381  1.256332
# 55         (oldpeak_bin_oldpeak_low, sex_sex_male)                (output_no_disease)  0.241935    0.937500  1.236702
# 101            (thall_thall_3, chol_bin_chol_high)  (output_no_disease, sex_sex_male)  0.161290    0.833333  1.230159
# 71              (oldpeak_bin_oldpeak_low, cp_cp_0)                (output_no_disease)  0.209677    0.928571  1.224924