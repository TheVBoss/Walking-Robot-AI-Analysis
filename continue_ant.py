import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("Ant-v5")

# Load the previously trained actor and critic
model = PPO.load("ant_ppo", env=env)

# Continue training for another 500,000 steps
model.learn(
    total_timesteps=500_000,
    reset_num_timesteps=False
)

# Save seperately so we keep our og model\
model.save("ant_ppo_600k")

env.close()