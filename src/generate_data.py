"""Generate a synthetic Smart-Building Energy Consumption dataset (regression)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def generate(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    hour = rng.integers(0, 24, n)
    day_of_week = rng.integers(0, 7, n)
    month = rng.integers(1, 13, n)
    # outdoor temperature: seasonal + daily cycle + noise
    outdoor_temp = (15 + 12 * np.sin((month - 4) / 12 * 2 * np.pi)
                    + 5 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, n))
    humidity = np.clip(60 - 0.8 * (outdoor_temp - 15) + rng.normal(0, 8, n), 15, 100)
    solar_radiation = np.clip(600 * np.sin((hour - 6) / 12 * np.pi), 0, None) * rng.uniform(0.3, 1.0, n)
    wind_speed = np.abs(rng.normal(4, 2, n))
    is_weekend = (day_of_week >= 5).astype(int)
    occupancy = np.clip(
        np.where(is_weekend == 1, 10, 80) * np.exp(-((hour - 13) ** 2) / 40)
        + rng.normal(0, 5, n), 0, None)
    building_area = rng.uniform(500, 5000, n)
    insulation_level = rng.integers(1, 6, n)            # 1 = poor ... 5 = excellent
    hvac_setpoint = rng.uniform(20, 26, n)
    lighting_load = rng.uniform(5, 25, n) * (hour.__ge__(7) & hour.__le__(20))

    hvac = (np.abs(outdoor_temp - hvac_setpoint) ** 1.3) * (building_area / 1000) / insulation_level * 4
    energy = (20 + 0.03 * building_area + hvac + 0.25 * occupancy
              + 0.8 * lighting_load - 0.01 * solar_radiation
              + 0.15 * humidity * (outdoor_temp > 25) + 0.5 * wind_speed
              + 8 * np.sin(hour / 24 * 2 * np.pi) ** 2
              + rng.normal(0, 4, n))
    # inject 1 % missing values in two columns to mimic real data
    df = pd.DataFrame(dict(hour=hour, day_of_week=day_of_week, month=month,
        outdoor_temp=outdoor_temp, humidity=humidity, solar_radiation=solar_radiation,
        wind_speed=wind_speed, is_weekend=is_weekend, occupancy=occupancy,
        building_area=building_area, insulation_level=insulation_level,
        hvac_setpoint=hvac_setpoint, lighting_load=lighting_load, energy_kwh=energy))
    for col in ["humidity", "wind_speed"]:
        df.loc[rng.choice(n, int(0.01 * n), replace=False), col] = np.nan
    return df


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(RAW_DIR / "building_energy.csv", index=False)
    df.to_excel(RAW_DIR / "building_energy.xlsx", index=False)
    print(df.shape)
    print(df.describe().T[["mean", "std", "min", "max"]])
