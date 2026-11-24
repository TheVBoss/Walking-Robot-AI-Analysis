
import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from friction_observation_wrapper import FrictionObservationWrapper


MODEL_NAME = "ant_friction_conditioned_600k"
OUTPUT_PREFIX = "ant_friction_conditioned"

FRICTION_LEVELS = {
    "low": 0.3,
    "normal": 1.0,
    "high": 2.0
}

NUM_EPISODES = 20
MAX_STEPS = 1000
MIN_WALKING_SPEED = 0.5

# Load the trained model
model = PPO.load(MODEL_NAME)


for terrain, friction in FRICTION_LEVELS.items():

    # Create a fresh environment for each terrain
    env = FrictionObservationWrapper(
        gym.make("Ant-v5"),
        min_friction=0.3,
        max_friction=2.0
    )

    floor_id = env.unwrapped.model.geom("floor").id

    print(f"\n=== {terrain.upper()} TERRAIN ===")

    results = []

    for episode in range(NUM_EPISODES):

        seed = 42 + episode

        # Reset the environment
        obs, info = env.reset(seed=seed)

        # Override the randomly sampled friction
        env.current_friction = friction
        env.unwrapped.model.geom_friction[floor_id, 0] = friction

        # Update the friction value in the observation
        obs[-1] = friction

        if episode == 0:
            print("Floor friction:", env.unwrapped.model.geom_friction[floor_id])
            print("Friction given to PPO:", obs[-1])

        initial_x = float(env.unwrapped.data.qpos[0])

        total_reward = 0.0
        total_control_effort = 0.0
        terminated = False
        truncated = False

        for step in range(MAX_STEPS):

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            total_control_effort += float(np.sum(action ** 2))

            if terminated or truncated:
                break

        steps_completed = step + 1
        elapsed_time = steps_completed * env.unwrapped.dt

        final_x = float(env.unwrapped.data.qpos[0])

        forward_distance = final_x - initial_x
        average_speed = forward_distance / elapsed_time
        average_effort = total_control_effort / steps_completed

        survived = steps_completed == MAX_STEPS and not terminated

        walking_success = (
            survived and average_speed >= MIN_WALKING_SPEED
        )

        results.append({
            "episode": episode + 1,
            "seed": seed,
            "friction": friction,
            "reward": total_reward,
            "steps": steps_completed,
            "distance_m": forward_distance,
            "speed_m_s": average_speed,
            "control_effort": average_effort,
            "survived": survived,
            "walking_success": walking_success
        })

        print(
            f"Episode {episode + 1:02d}: "
            f"Distance={forward_distance:.2f} m, "
            f"Speed={average_speed:.2f} m/s, "
            f"Steps={steps_completed}, "
            f"Walking success={walking_success}"
        )

    df = pd.DataFrame(results)

    filename = f"{OUTPUT_PREFIX}_{terrain}_results.csv"
    df.to_csv(filename, index=False)

    print(f"\n{terrain.upper()} SUMMARY")

    print(df[
        ["reward", "steps", "distance_m", "speed_m_s", "control_effort"]
    ].agg(["mean", "std"]))

    print(f"Survival rate: {df['survived'].mean() * 100:.1f}%")
    print(f"Walking success rate: {df['walking_success'].mean() * 100:.1f}%")
    print(f"Saved: {filename}")

    env.close()


print("\nAll three friction evaluations completed.")
