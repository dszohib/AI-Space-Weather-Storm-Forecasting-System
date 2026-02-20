import os
from generate_dataset import generate_space_weather_dataset
from train_model import train_storm_model
from generate_report import generate_report
from plot_graphs import plot_graphs

def run_pipeline():
    print("\n🚀 Running AI Space Weather Storm Forecasting Pipeline...\n")

    if not os.path.exists("data/space_weather.csv"):
        generate_space_weather_dataset()

    train_storm_model()
    generate_report()
    plot_graphs()

    print("\n✅ Full pipeline executed successfully.\n")

if __name__ == "__main__":
    run_pipeline()
