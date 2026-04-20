"""
Module 5 Week B — Applied Lab: Trees & Ensembles

Build and evaluate decision tree and random forest models on the Petra
Telecom churn dataset. Handle class imbalance honestly (class_weight as an
operating-point tool at a fixed threshold), evaluate with PR-AUC and
calibration, and demonstrate what tree models capture that linear models
cannot.

Complete the 12 functions below. See the lab guide for task-by-task detail.
Run with:  python lab_trees.py
Tests:     pytest tests/ -v
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    average_precision_score,
    classification_report,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen",
    "has_partner", "has_dependents", "contract_months"
]

OUTPUT_DIR = "results"


def load_and_split(filepath="data/telecom_churn.csv", random_state=42):
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_decision_tree(X_train, y_train, max_depth=5, random_state=42):
    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    dt.fit(X_train, y_train)
    return dt


def compute_ece(y_true, y_prob, n_bins=10):
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    n = len(y_true)

    order = np.argsort(y_prob)
    y_true = y_true[order]
    y_prob = y_prob[order]

    bins = np.array_split(np.arange(n), n_bins)

    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        mean_prob = y_prob[b].mean()
        frac_positive = y_true[b].mean()
        ece += (len(b) / n) * abs(mean_prob - frac_positive)

    return ece


def compare_dt_calibration(X_train, X_test, y_train, y_test):
    dt_unbounded = build_decision_tree(
        X_train, y_train, max_depth=None, random_state=42
    )
    y_prob_unbounded = dt_unbounded.predict_proba(X_test)[:, 1]
    ece_unbounded = compute_ece(y_test, y_prob_unbounded)

    dt_depth_5 = build_decision_tree(
        X_train, y_train, max_depth=5, random_state=42
    )
    y_prob_depth_5 = dt_depth_5.predict_proba(X_test)[:, 1]
    ece_depth_5 = compute_ece(y_test, y_prob_depth_5)

    return {
        "ece_unbounded": ece_unbounded,
        "ece_depth_5": ece_depth_5
    }


def build_random_forest(X_train, y_train, n_estimators=100, max_depth=10,
                        class_weight=None, random_state=42):
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state
    )
    rf.fit(X_train, y_train)
    return rf


def get_feature_importances(model, feature_names):
    importances = model.feature_importances_
    feature_dict = dict(zip(feature_names, importances))
    sorted_features = dict(
        sorted(feature_dict.items(), key=lambda x: x[1], reverse=True)
    )
    return sorted_features


def evaluate_recall_at_threshold(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return recall_score(y_test, y_pred, zero_division=0)


def compute_pr_auc(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    return average_precision_score(y_test, y_prob)


def plot_pr_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    PrecisionRecallDisplay.from_estimator(
        rf_default, X_test, y_test, name="RF (default)", ax=ax
    )
    PrecisionRecallDisplay.from_estimator(
        rf_balanced, X_test, y_test, name="RF (balanced)", ax=ax
    )

    ax.set_title("Precision-Recall Curves")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_curves(rf_default, rf_balanced, X_test, y_test, output_path):
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    CalibrationDisplay.from_estimator(
        rf_default, X_test, y_test,
        name="RF (default)", ax=ax, n_bins=10
    )
    CalibrationDisplay.from_estimator(
        rf_balanced, X_test, y_test,
        name="RF (balanced)", ax=ax, n_bins=10
    )

    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")
    ax.set_title("Calibration Curves")
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_logistic_regression(X_train_scaled, y_train, random_state=42):
    lr = LogisticRegression(max_iter=1000, random_state=random_state)
    lr.fit(X_train_scaled, y_train)
    return lr


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test_raw,
                                     X_test_scaled, y_test, feature_names,
                                     min_diff=0.15):
    rf_proba = rf_model.predict_proba(X_test_raw)[:, 1]
    lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

    prob_diff = np.abs(rf_proba - lr_proba)
    sample_idx = int(np.argmax(prob_diff))

    if prob_diff[sample_idx] < min_diff:
        return None

    feature_values = {
        name: X_test_raw.iloc[sample_idx][name]
        for name in feature_names
    }

    return {
        "sample_idx": sample_idx,
        "feature_values": feature_values,
        "rf_proba": float(rf_proba[sample_idx]),
        "lr_proba": float(lr_proba[sample_idx]),
        "prob_diff": float(prob_diff[sample_idx]),
        "true_label": int(y_test.iloc[sample_idx]),
    }


def main():
    """Orchestrate all 7 lab tasks. Run with: python lab_trees.py"""
    os.makedirs("results", exist_ok=True)

    # Task 1: Load + split
    X_train, X_test, y_train, y_test = load_and_split()
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  Churn rate: {y_train.mean():.2%}")

    # Task 2: Decision tree + calibration comparison
    dt = build_decision_tree(X_train, y_train)

    print(f"\n--- Classification Report: Decision Tree (max_depth=5) ---")
    print(classification_report(y_test, dt.predict(X_test), zero_division=0))

    plt.figure(figsize=(14, 8))
    plot_tree(dt, feature_names=NUMERIC_FEATURES, max_depth=3,
              filled=True, fontsize=8)
    plt.savefig("results/decision_tree.png", dpi=100, bbox_inches="tight")
    plt.close()

    cal = compare_dt_calibration(X_train, X_test, y_train, y_test)
    print(f"\n--- Expected Calibration Error (ECE) ---")
    print(f"DT ECE (max_depth=None): {cal['ece_unbounded']:.3f}")
    print(f"DT ECE (max_depth=5):    {cal['ece_depth_5']:.3f}")

    dt_pr_auc = compute_pr_auc(dt, X_test, y_test)

    # Task 3: Random forest + feature importances
    rf = build_random_forest(X_train, y_train)
    imp = get_feature_importances(rf, NUMERIC_FEATURES)

    print(f"\n--- Classification Report: RF default ---")
    print(classification_report(y_test, rf.predict(X_test), zero_division=0))

    print(f"\n--- Random Forest Feature Importances (all) ---")
    for name, value in imp.items():
        print(f"  {name:<22s} {value:.3f}")

    print(f"\n--- Top 5 Feature Importances ---")
    top5 = list(imp.items())[:5]
    for name, value in top5:
        print(f"  {name:<22s} {value:.3f}")

    # Task 4: Balanced RF + recall@0.5 comparison + PR-AUC
    rf_bal = build_random_forest(X_train, y_train, class_weight="balanced")

    print(f"\n--- Classification Report: RF balanced ---")
    print(classification_report(y_test, rf_bal.predict(X_test), zero_division=0))

    r_def = evaluate_recall_at_threshold(rf, X_test, y_test, threshold=0.5)
    r_bal = evaluate_recall_at_threshold(rf_bal, X_test, y_test, threshold=0.5)

    print(f"\n--- class_weight effect at default 0.5 threshold ---")
    print(f"RF default recall@0.5:  {r_def:.3f}")
    print(f"RF balanced recall@0.5: {r_bal:.3f}  (ratio: {r_bal / max(r_def, 1e-9):.2f}x)")
    print("Important: This recall comparison is specifically at the default 0.5 threshold.")

    auc_def = compute_pr_auc(rf, X_test, y_test)
    auc_bal = compute_pr_auc(rf_bal, X_test, y_test)

    print(f"\n--- PR-AUC (threshold-independent ranking quality) ---")
    print(f"DT (max_depth=5): {dt_pr_auc:.3f}")
    print(f"RF default:       {auc_def:.3f}")
    print(f"RF balanced:      {auc_bal:.3f}")
    print("Note: class_weight='balanced' shifts the operating point at a fixed threshold;")
    print("it does not improve the underlying ranking quality (PR-AUC).")

    # Task 5: PR curves + calibration curves
    plot_pr_curves(rf, rf_bal, X_test, y_test, "results/pr_curves.png")
    plot_calibration_curves(rf, rf_bal, X_test, y_test, "results/calibration_curves.png")
    print(f"\nSaved: results/pr_curves.png")
    print(f"Saved: results/calibration_curves.png")
    print(f"Saved: results/decision_tree.png")

    # Task 6: Tree-vs-linear disagreement
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = build_logistic_regression(X_train_scaled, y_train)

    print(f"\n--- Classification Report: Logistic Regression ---")
    print(classification_report(y_test, lr.predict(X_test_scaled), zero_division=0))

    lr_auc = average_precision_score(y_test, lr.predict_proba(X_test_scaled)[:, 1])
    print(f"\nLR PR-AUC: {lr_auc:.3f}")

    d = find_tree_vs_linear_disagreement(
        rf, lr, X_test, X_test_scaled, y_test, NUMERIC_FEATURES
    )

    if d:
        print(f"\n--- Tree-vs-linear disagreement ---")
        print(f"Sample idx: {d['sample_idx']}")
        print(f"RF P(churn=1): {d['rf_proba']:.3f}")
        print(f"LR P(churn=1): {d['lr_proba']:.3f}")
        print(f"|diff|: {d['prob_diff']:.3f}")
        print(f"True label: {d['true_label']}")
        print(f"Feature values: {d['feature_values']}")
    else:
        print("\n--- Tree-vs-linear disagreement ---")
        print("No sample found with probability difference >= 0.15")


if __name__ == "__main__":
    main()