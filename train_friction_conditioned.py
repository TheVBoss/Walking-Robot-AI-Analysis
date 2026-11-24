import gymnasium as gym
from stable_baselines3 import PPO
from friction_observation_wrapper import FrictionObservationWrapper

TRAIN_SEED = 42

env = FrictionObservationWrapper(
    gym.make("Ant-v5"),
    min_friction=0.3,
    max_friction=2.0    
)

model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=0.0003,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    seed=TRAIN_SEED,
    tensorboard_log="./ant_tensorboard/",
    verbose=1
)

model.learn(
    total_timesteps=600_000,
    tb_log_name="friction_conditioned"
)

model.save("ant_friction_conditioned_600k")

env.close()