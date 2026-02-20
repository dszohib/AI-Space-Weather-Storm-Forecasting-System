import joblib
import pandas as pd
import numpy as np

from feature_engineering import add_time_series_features

def predict_storm_risk():
    model = joblib.load("models/storm_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    print("\n🌌 Enter Space Weather Values (latest sample):\n")

    solar_wind_speed = float(input("Solar Wind Speed (km/s): "))
    solar_wind_density = float(input("Solar Wind Density: "))
    magnetic_field_bt = float(input("Magnetic Field Bt: "))
    magnetic_field_bz = float(input("Magnetic Field Bz: "))
    proton_flux = float(input("Proton Flux: "))
    xray_flux = float(input("X-ray Flux: "))

    # create dummy past rows so rolling features work
    base = pd.DataFrame([{
        "solar_wind_speed": solar_wind_speed,
        "solar_wind_density": solar_wind_density,
        "magnetic_field_bt": magnetic_field_bt,
        "magnetic_field_bz": magnetic_field_bz,
        "proton_flux": proton_flux,
        "xray_flux": xray_flux,
        "storm_event": 0
    }] * 10)

    engineered = add_time_series_features(base)
    X = engineered.drop("storm_event", axis=1)

    X = X[feature_columns]
    X_scaled = scaler.transform(X)

    prob = model.predict_proba(X_scaled)[-1][1] * 100
    pred = model.predict(X_scaled)[-1]

    print("\n==============================")
    print("⚡ SPACE WEATHER STORM FORECAST")
    print("==============================")

    if pred == 1:
        print("🚨 HIGH RISK: Geomagnetic Storm Expected")
    else:
        print("✅ LOW RISK: No Major Storm Expected")

    print(f"📊 Storm Probability: {prob:.2f}%")
    print("==============================\n")

if __name__ == "__main__":
    predict_storm_risk()
