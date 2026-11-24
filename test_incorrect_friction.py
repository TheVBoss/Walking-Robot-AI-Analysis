
import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from friction_observation_wrapper import FrictionObservationWrapper

MODEL_NAME = "ant_friction_conditioned_600k"

ACTUAL_FRICTION = 2.0
OBSERVED_FRICTIONS = [2.0, 0.3, 1.0]

NUM_EPISODES = 20
MAX_STEPS = 1000

model = PPO.load(MODEL_NAME)

results = []

for observed_friction in OBSERVED_FRICTIONS:

    env = FrictionObservationWrapper(
        gym.make("Ant-v5"),
        min_friction=0.3,
        max_friction=2.0
    )

    floor_id = env.unwrapped.model.geom("floor").id

    print(f"\nActual friction: {ACTUAL_FRICTION}")
    print(f"Friction given to PPO: {observed_friction}")

    for episode in range(NUM_EPISODES):

        obs, info = env.reset(seed=42 + episode)

        # Keep the physical friction fixed at 2.0
        env.current_friction = ACTUAL_FRICTION
        env.unwrapped.model.geom_friction[
            floor_id, 0
        ] = ACTUAL_FRICTION

        # Give PPO a different friction value
        obs[-1] = observed_friction

        initial_x = float(env.unwrapped.data.qpos[0])

        terminated = False
        total_reward = 0.0

        for step in range(MAX_STEPS):

            # Update friction input before every prediction
            obs[-1] = observed_friction

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)

            if terminated or truncated:
                break

        steps_completed = step + 1
        final_x = float(env.unwrapped.data.qpos[0])

        distance = final_x - initial_x
        speed = distance / (steps_completed * env.unwrapped.dt)

        survived = steps_completed == MAX_STEPS and not terminated
        walking_success = survived and speed >= 0.5

        results.append({
            "observed_friction": observed_friction,
            "actual_friction": ACTUAL_FRICTION,
            "seed": 42 + episode,
            "reward": total_reward,
            "steps": steps_completed,
            "distance_m": distance,
            "speed_m_s": speed,
            "survived": survived,
            "walking_success": walking_success
        })

    env.close()

df = pd.DataFrame(results)

df.to_csv("incorrect_friction_results.csv", index=False)

for observed_friction in OBSERVED_FRICTIONS:

    subset = df[df["observed_friction"] == observed_friction]

    print(f"\nPPO told friction = {observed_friction}")
    print(f"Mean speed: {subset['speed_m_s'].mean():.3f} m/s")
    print(f"Mean distance: {subset['distance_m'].mean():.2f} m")
    print(f"Survival: {subset['survived'].mean() * 100:.1f}%")
    print(f"Walking success: {subset['walking_success'].mean() * 100:.1f}%")
