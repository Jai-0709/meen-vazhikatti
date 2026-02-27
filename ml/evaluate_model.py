"""
evaluate_model.py — Load a trained model and print detailed evaluation metrics.
Can be run standalone to check model performance.
"""

import os
import json
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report
)
from sklearn.model_selection import train_test_split


def evaluate():
    ml_dir = os.path.dirname(__file__)
    model_path = os.path.join(ml_dir, "fish_model.pkl")
    data_path = os.path.join(ml_dir, "training_data.csv")

    if not os.path.exists(model_path):
        print("⚠ fish_model.pkl not found. Run train_model.py first.")
        return
    if not os.path.exists(data_path):
        print("⚠ training_data.csv not found. Run prepare_data.py first.")
        return

    model = joblib.load(model_path)
    df = pd.read_csv(data_path)

    feature_cols = [
        "sst", "chlorophyll", "wind_speed", "wave_height",
        "rainfall", "month", "distance_km", "season_NE", "season_SW"
    ]
    X = df[feature_cols]
    y = df["fish_present"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    y_pred = model.predict(X_test)

    print("\n📈 Model Evaluation Report")
    print("=" * 40)
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"  F1 Score:  {f1_score(y_test, y_pred):.4f}")
    print("\n" + classification_report(y_test, y_pred, target_names=["No Fish", "Fish Present"]))

    # Show model info if available
    info_path = os.path.join(ml_dir, "model_info.json")
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        print("Feature Importance:")
        for feat, imp in sorted(info.get("feature_importance", {}).items(), key=lambda x: -x[1]):
            bar = "█" * int(imp * 50)
            print(f"  {feat:15s} {imp:.4f} {bar}")


if __name__ == "__main__":
    evaluate()
