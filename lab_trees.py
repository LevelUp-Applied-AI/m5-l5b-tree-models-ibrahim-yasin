import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split


def build_random_forest(
    X_train,
    y_train,
    n_estimators=100,
    max_depth=10,
    class_weight=None,
    random_state=42
):
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state
    )
    rf.fit(X_train, y_train)
    return rf


# 1) load data
df = pd.read_csv("data/telecom_churn.csv")

# 2) define features and target
X = df.drop(columns=["churned"])

# إذا عندك customer_id احذفه لأنه غالبًا غير مفيد
if "customer_id" in X.columns:
    X = X.drop(columns=["customer_id"])

y = df["churned"]

# 3) one-hot encode categorical columns
X = pd.get_dummies(X, drop_first=True)

# 4) split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5) train balanced random forest
rf_balanced = build_random_forest(
    X_train,
    y_train,
    n_estimators=100,
    max_depth=10,
    class_weight="balanced"
)

# 6) get predicted probabilities
y_prob = rf_balanced.predict_proba(X_test)[:, 1]

# 7) threshold sweep
thresholds = np.arange(0.1, 0.91, 0.05)

precisions = []
recalls = []
f1_scores = []

for threshold in thresholds:
    y_pred = (y_prob >= threshold).astype(int)

    precisions.append(precision_score(y_test, y_pred, zero_division=0))
    recalls.append(recall_score(y_test, y_pred, zero_division=0))
    f1_scores.append(f1_score(y_test, y_pred, zero_division=0))

precisions = np.array(precisions)
recalls = np.array(recalls)
f1_scores = np.array(f1_scores)

# 8) best threshold by F1
best_f1_index = np.argmax(f1_scores)
best_f1_threshold = thresholds[best_f1_index]
best_f1_value = f1_scores[best_f1_index]

# 9) first threshold with recall >= 0.80
recall_80_indices = np.where(recalls >= 0.80)[0]
if len(recall_80_indices) > 0:
    recall_80_threshold = thresholds[recall_80_indices[0]]
    recall_80_value = recalls[recall_80_indices[0]]
else:
    recall_80_threshold = None
    recall_80_value = None

# 10) save figure
os.makedirs("results", exist_ok=True)

plt.figure(figsize=(10, 6))
plt.plot(thresholds, precisions, marker="o", label="Precision")
plt.plot(thresholds, recalls, marker="o", label="Recall")
plt.plot(thresholds, f1_scores, marker="o", label="F1")

plt.axvline(
    best_f1_threshold,
    linestyle="--",
    label=f"Best F1 threshold = {best_f1_threshold:.2f}"
)

if recall_80_threshold is not None:
    plt.axvline(
        recall_80_threshold,
        linestyle=":",
        label=f"Recall >= 0.80 threshold = {recall_80_threshold:.2f}"
    )

plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Threshold Sweep for Balanced Random Forest")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/threshold_sweep.png", dpi=150, bbox_inches="tight")
plt.close()

# 11) print results
print(f"Best F1 threshold: {best_f1_threshold:.2f} (F1 = {best_f1_value:.3f})")

if recall_80_threshold is not None:
    print(f"Threshold with recall >= 0.80: {recall_80_threshold:.2f} (Recall = {recall_80_value:.3f})")
else:
    print("No threshold achieved recall >= 0.80")

# 12) optional table
results_df = pd.DataFrame({
    "threshold": thresholds,
    "precision": precisions,
    "recall": recalls,
    "f1": f1_scores
})

print("\nThreshold sweep results:")
print(results_df.to_string(index=False))