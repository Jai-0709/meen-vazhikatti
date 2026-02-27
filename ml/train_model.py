"""
train_model.py — Train an XGBoost classifier to predict fish presence.

Machine Learning Concepts (for the project report):

What is XGBoost?
  XGBoost (eXtreme Gradient Boosting) is an ensemble learning algorithm that
  builds many small decision trees sequentially. Each new tree corrects the
  errors of the previous ones. It's the most popular ML algorithm for tabular
  data because it's fast, accurate, and handles missing values well.
  We chose XGBoost over Random Forest because it typically achieves higher
  accuracy on structured/tabular data through its gradient boosting approach.

What is Cross-Validation?
  Instead of evaluating the model on a single train/test split (which can be
  lucky or unlucky), we split the data into K=5 folds. We train on 4 folds
  and test on the remaining 1, rotating through all 5 combinations. The
  average score across all 5 folds gives us a more reliable accuracy estimate.

What are Precision, Recall, and F1?
  - Precision: Of all zones we predicted as "fish present," what % actually
    had fish? High precision = fewer wasted fuel trips.
  - Recall: Of all zones that actually had fish, what % did we correctly
    predict? High recall = fewer missed catching opportunities.
  - F1 Score: The harmonic mean of precision and recall — a single balanced
    metric. F1 = 2 × (Precision × Recall) / (Precision + Recall).

What is Feature Importance?
  After training, XGBoost assigns an importance score to each input feature
  based on how often and how effectively it was used to split decisions in
  the trees. Higher importance = that feature is more influential in the
  prediction. For fishing, we expect SST and chlorophyll to be most important.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving charts
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from xgboost import XGBClassifier


def train():
    """Train the XGBoost fish presence model and save artifacts."""
    ml_dir = os.path.dirname(__file__)
    data_path = os.path.join(ml_dir, "training_data.csv")

    # -------------------------------------------------------------------
    # 1. Load Data
    # -------------------------------------------------------------------
    print("\n🧠 Training XGBoost Fish Prediction Model...\n")

    if not os.path.exists(data_path):
        print("⚠ training_data.csv not found. Run prepare_data.py first.")
        return

    df = pd.read_csv(data_path)
    print(f"  Loaded {len(df)} samples from training_data.csv")

    # Features and target
    feature_cols = [
        "sst", "chlorophyll", "wind_speed", "wave_height",
        "rainfall", "month", "distance_km", "season_NE", "season_SW"
    ]
    X = df[feature_cols]
    y = df["fish_present"]

    # -------------------------------------------------------------------
    # 2. Train/Test Split (80/20, stratified to preserve class balance)
    # -------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set:     {len(X_test)} samples")

    # -------------------------------------------------------------------
    # 3. Train XGBoost Model
    # -------------------------------------------------------------------
    # XGBoost hyperparameters:
    #   n_estimators=300  — Build 300 sequential trees
    #   max_depth=6       — Each tree can be up to 6 levels deep
    #   learning_rate=0.05 — Small steps prevent overfitting
    #   subsample=0.8     — Each tree sees 80% of the data (bagging)
    #   colsample_bytree=0.8 — Each tree sees 80% of features (feature bagging)
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
        use_label_encoder=False,
    )

    print("\n  Training XGBoost (300 trees, depth=6)...")
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # -------------------------------------------------------------------
    # 4. Evaluate on Test Set
    # -------------------------------------------------------------------
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\n  📈 Test Set Metrics:")
    print(f"     Accuracy:  {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"     Precision: {precision:.4f}")
    print(f"     Recall:    {recall:.4f}")
    print(f"     F1 Score:  {f1:.4f}")

    # -------------------------------------------------------------------
    # 5. 5-Fold Cross Validation (more robust accuracy estimate)
    # -------------------------------------------------------------------
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()
    print(f"\n  🔄 5-Fold Cross Validation:")
    print(f"     Scores:  {[f'{s:.4f}' for s in cv_scores]}")
    print(f"     Mean:    {cv_mean:.4f} ± {cv_std:.4f}")

    # -------------------------------------------------------------------
    # 6. Full Classification Report
    # -------------------------------------------------------------------
    print(f"\n  📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Fish", "Fish Present"]))

    # -------------------------------------------------------------------
    # 7. Save Confusion Matrix Chart
    # -------------------------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["No Fish", "Fish Present"],
                yticklabels=["No Fish", "Fish Present"], ax=ax)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title('Fish Presence Prediction — Confusion Matrix', fontsize=14)
    plt.tight_layout()
    cm_path = os.path.join(ml_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"  📊 Confusion matrix saved to {cm_path}")

    # -------------------------------------------------------------------
    # 8. Save Feature Importance Chart
    # -------------------------------------------------------------------
    importances = model.feature_importances_
    importance_dict = dict(zip(feature_cols, [round(float(v), 4) for v in importances]))
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.ocean(np.linspace(0.3, 0.8, len(feature_cols)))
    ax.barh(range(len(feature_cols)),
            importances[sorted_idx],
            color=colors)
    ax.set_yticks(range(len(feature_cols)))
    ax.set_yticklabels([feature_cols[i] for i in sorted_idx])
    ax.set_xlabel('Feature Importance (Gain)', fontsize=12)
    ax.set_title('XGBoost Feature Importance — What Drives Fish Presence?', fontsize=14)
    plt.tight_layout()
    fi_path = os.path.join(ml_dir, "feature_importance.png")
    fig.savefig(fi_path, dpi=150)
    plt.close(fig)
    print(f"  📊 Feature importance saved to {fi_path}")

    # -------------------------------------------------------------------
    # 9. Save Model with joblib
    # -------------------------------------------------------------------
    model_path = os.path.join(ml_dir, "fish_model.pkl")
    joblib.dump(model, model_path)
    print(f"  💾 Model saved to {model_path}")

    # -------------------------------------------------------------------
    # 10. Save Model Info JSON (for the API)
    # -------------------------------------------------------------------
    info = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "cv_accuracy": round(cv_mean, 4),
        "cv_std": round(cv_std, 4),
        "features": feature_cols,
        "n_training_samples": len(X_train),
        "n_test_samples": len(X_test),
        "n_total_samples": len(df),
        "model_type": "XGBoost (XGBClassifier)",
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "feature_importance": importance_dict,
    }
    info_path = os.path.join(ml_dir, "model_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"  📄 Model info saved to {info_path}")

    print("\n✅ Model training complete!\n")
    return model


if __name__ == "__main__":
    train()
