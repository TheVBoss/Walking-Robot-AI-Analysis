
import gymnasium as gym
from stable_baselines3 import PPO
from friction_wrapper import FrictionRandomisationWrapper

# 1. Create the environment
env = gym.make(
    "Ant-v5",
    forward_reward_weight=1.0
)

# 2. Randomise friction every episode
env = FrictionRandomisationWrapper(
    env,
    min_friction=0.3,
    max_friction=2.0
)

# 3. Create a brand new PPO model
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    seed=42,
    tensorboard_log="./ant_tensorboard/",
    verbose=1
)

# 4. Train from scratch
model.learn(
    total_timesteps=600_000,
    tb_log_name="random_ant_from_scratch"
)

# 5. Save separately
model.save("ant_ppo_random_scratch_600k")

env.close()
