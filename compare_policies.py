import pandas as pd


files = {
    "Original, low": "ant_slippery_results.csv",
    "Original, normal": "ant_normal_priority1_results.csv",
    "Randomised, low": "ant_random_policy_low_friction_results.csv",
    "Randomised, normal": "ant_random_policy_normal_results.csv",
    "Randomised, high": "ant_random_policy_high_friction_results.csv"
}


for name, filename in files.items():
    df = pd.read_csv(filename)

    walking_success = (
        (df["steps"] == 1000) &
        (df["speed_m_s"] >= 0.5)
    )

    print(f"{name}: {walking_success.mean() * 100:.1f}%")