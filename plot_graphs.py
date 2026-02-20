import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from feature_engineering import add_time_series_features

def plot_graphs():
    df = pd.read_csv("data/space_weather.csv")
    df = add_time_series_features(df)

    X = df.drop("storm_event", axis=1)
    y = df["storm_event"]

    model = joblib.load("models/storm_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    X = X[feature_columns]
    X_scaled = scaler.transform(X)

    y_pred = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)[:, 1] * 100

    os.makedirs("plots", exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Storm", "Storm"])
    disp.plot()
    plt.title("Confusion Matrix - Space Storm Prediction")
    plt.savefig("plots/confusion_matrix.png", dpi=300)
    plt.close()

    # Probability Distribution
    plt.figure(figsize=(8, 5))
    plt.hist(probs, bins=30)
    plt.title("Storm Probability Distribution")
    plt.xlabel("Storm Probability (%)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig("plots/storm_probability_distribution.png", dpi=300)
    plt.close()

    # Feature Importance (GradientBoosting supports feature_importances_)
    importances = model.feature_importances_

    plt.figure(figsize=(10, 6))
    plt.bar(feature_columns, importances)
    plt.xticks(rotation=90)
    plt.title("Feature Importance - Storm Prediction")
    plt.tight_layout()
    plt.savefig("plots/feature_importance.png", dpi=300)
    plt.close()

    print("✅ Graphs saved in plots/")
    print("📌 confusion_matrix.png")
    print("📌 storm_probability_distribution.png")
    print("📌 feature_importance.png")

if __name__ == "__main__":
    plot_graphs()
