import pandas as pd

def add_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    numeric_cols = [
        "solar_wind_speed",
        "solar_wind_density",
        "magnetic_field_bt",
        "magnetic_field_bz",
        "proton_flux",
        "xray_flux"
    ]

    for col in numeric_cols:
        df[f"{col}_rolling_mean_5"] = df[col].rolling(window=5).mean()
        df[f"{col}_rolling_std_5"] = df[col].rolling(window=5).std()
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_3"] = df[col].shift(3)

    df = df.dropna().reset_index(drop=True)
    return df
