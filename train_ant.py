import gymnasium as gym
from stable_baselines3 import PPO

# Step 1: Create the Ant environment
env = gym.make("Ant-v5")

# Step 2: Create our PPO model
model = PPO(policy="MlpPolicy",
            env=env,
            learning_rate=0.0003,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            verbose=1)

# Step 3: Train the neural networks
model.learn(total_timesteps=100_000)

# Step 4: Save the trained model
model.save("ant_ppo")

# Step 5: Close the enviornment
env.close()