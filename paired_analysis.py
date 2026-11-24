
import pandas as pd
import numpy as np

# Load both policies at high friction
random_df = pd.read_csv(
    "ant_random_scratch_high_results.csv"
)

conditioned_df = pd.read_csv(
    "ant_friction_conditioned_high_results.csv"
)

# Match episodes using their evaluation seeds
df = pd.merge(
    random_df,
    conditioned_df,
    on="seed",
    suffixes=("_random", "_conditioned")
)

# Calculate speed differences for each seed
df["speed_difference"] = (
    df["speed_m_s_conditioned"]
    - df["speed_m_s_random"]
)

print("PAIRED SPEED DIFFERENCES")

print(df[[
    "seed",
    "speed_m_s_random",
    "speed_m_s_conditioned",
    "speed_difference"
]])

print("\nMean speed improvement:")
print(df["speed_difference"].mean())

print("\nNumber of seeds where conditioned PPO was faster:")
print((df["speed_difference"] > 0).sum(), "out of", len(df))

from scipy import stats

differences = df["speed_difference"]

mean_diff = differences.mean()
std_diff = differences.std()
n = len(differences)

standard_error = std_diff / np.sqrt(n)

t_critical = stats.t.ppf(0.975, df=n - 1)

ci_lower = mean_diff - t_critical * standard_error
ci_upper = mean_diff + t_critical * standard_error

print(f"\n95% CI: [{ci_lower:.3f}, {ci_upper:.3f}] m/s")

df["distance_difference"] = (
    df["distance_m_conditioned"]
    - df["distance_m_random"]
)

differences = df["distance_difference"]

mean_diff = differences.mean()
std_diff = differences.std()
n = len(differences)

standard_error = std_diff / np.sqrt(n)
t_critical = stats.t.ppf(0.975, df=n - 1)

ci_lower = mean_diff - t_critical * standard_error
ci_upper = mean_diff + t_critical * standard_error

print(f"\nMean distance improvement: {mean_diff:.3f} m")
print(f"95% CI: [{ci_lower:.3f}, {ci_upper:.3f}] m")
print(
    "Seeds with greater distance:",
    (differences > 0).sum(),
    "out of",
    n
)


# Compare walking success on matching evaluation seeds

random_success = df["walking_success_random"].astype(bool)
conditioned_success = df["walking_success_conditioned"].astype(bool)

both_success = (random_success & conditioned_success).sum()
both_fail = (~random_success & ~conditioned_success).sum()

conditioned_only = (
    ~random_success & conditioned_success
).sum()

random_only = (
    random_success & ~conditioned_success
).sum()

print("\nPAIRED WALKING SUCCESS")
print("Both successful:", both_success)
print("Both failed:", both_fail)
print("Conditioned only successful:", conditioned_only)
print("Randomised only successful:", random_only)

from scipy.stats import binomtest

b = int(conditioned_only)
c = int(random_only)

result = binomtest(
    min(b, c),
    n=b + c,
    p=0.5,
    alternative="two-sided"
)

print(f"Exact McNemar p-value: {result.pvalue:.6f}")