import gymnasium as gym
from stable_baselines3 import PPO

from friction_wrapper import FrictionRandomisationWrapper

# Create the og ant env
env = gym.make("Ant-v5")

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
    verbose=1
)

# Train the model for 600k steps
model.learn(total_timesteps=600_000)

# Save
model.save("Ant_PPO_RANDOM_600K")

env.close()