import os
import numpy as np
import pandas as pd

DATA_PATH = "data/space_weather.csv"

def generate_space_weather_dataset(n_samples=5000):
    np.random.seed(42)

    # Simulated space weather signals (common in real NOAA datasets)
    solar_wind_speed = np.random.normal(450, 120, n_samples).clip(250, 900)
    solar_wind_density = np.random.normal(8, 4, n_samples).clip(1, 30)
    magnetic_field_bt = np.random.normal(6, 3, n_samples).clip(0.5, 20)
    magnetic_field_bz = np.random.normal(-1, 4, n_samples).clip(-20, 20)
    proton_flux = np.random.normal(100, 80, n_samples).clip(0, 500)
    xray_flux = np.random.normal(1.5, 1.2, n_samples).clip(0, 8)

    # Storm score (bz negative is a strong storm signal)
    storm_score = (
        0.004 * solar_wind_speed +
        0.06 * solar_wind_density +
        0.5 * magnetic_field_bt -
        0.9 * magnetic_field_bz +
        0.003 * proton_flux +
        0.4 * xray_flux
    )

    storm_score += np.random.normal(0, 2, n_samples)

    storm_label = (storm_score > np.percentile(storm_score, 75)).astype(int)

    df = pd.DataFrame({
        "solar_wind_speed": solar_wind_speed,
        "solar_wind_density": solar_wind_density,
        "magnetic_field_bt": magnetic_field_bt,
        "magnetic_field_bz": magnetic_field_bz,
        "proton_flux": proton_flux,
        "xray_flux": xray_flux,
        "storm_event": storm_label
    })

    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print(f"✅ Dataset generated: {DATA_PATH}")
    print(df.head())

if __name__ == "__main__":
    generate_space_weather_dataset()
