import gymnasium as gym
from stable_baselines3 import PPO

from friction_wrapper import FrictionRandomisationWrapper

# Reproducible training seed
TRAIN_SEED = 42

# Create Ant with a stronger forward movement reward
env = gym.make(
    "Ant-v5",
    forward_reward_weight=2.0
)

# Randomise friction every episode
env = FrictionRandomisationWrapper(
    env,
    min_friction=0.3,
    max_friction=2.0
)

# Create a new PPO model
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    seed=TRAIN_SEED,
    verbose=1
)

# Train with the same budget as our previous experiments
model.learn(total_timesteps=600_000)

# Save as a separate model
model.save("ant_ppo_random_reward2_600k")

env.close()