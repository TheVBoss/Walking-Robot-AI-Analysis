import gymnasium as gym
from friction_observation_wrapper import FrictionObservationWrapper

env = FrictionObservationWrapper(gym.make("Ant-v5"))

obs, info = env.reset(seed=42)

print("Observation shape:", obs.shape)
print("Declared shape:", env.observation_space.shape)
print("Current friction:", obs[-1])
print("Valid observation:", env.observation_space.contains(obs))

env.close()