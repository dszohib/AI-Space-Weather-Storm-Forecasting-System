import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import GradientBoostingClassifier

from feature_engineering import add_time_series_features

DATA_PATH = "data/space_weather.csv"

def train_storm_model():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("❌ Dataset missing. Run generate_dataset.py first.")

    df = pd.read_csv(DATA_PATH)
    df = add_time_series_features(df)

    X = df.drop("storm_event", axis=1)
    y = df["storm_event"]

    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    joblib.dump(model, "models/storm_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(feature_columns, "models/feature_columns.pkl")

    metrics = {
        "accuracy": acc,
        "classification_report": report
    }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("✅ Storm prediction model trained successfully.")
    print(f"📌 Accuracy: {acc:.4f}")
    print("📌 Model saved: models/storm_model.pkl")

if __name__ == "__main__":
    train_storm_model()
