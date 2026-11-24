import gymnasium as gym
from friction_wrapper import FrictionRandomisationWrapper

env = FrictionRandomisationWrapper(
    gym.make("Ant-v5"),
    min_friction=0.3,
    max_friction=2.0
)

for episode in range(5):

    obs,info = env.reset(seed=42 + episode)

    floor_id = env.unwrapped.model.geom("floor").id
    friction = env.unwrapped.model.geom_friction[floor_id, 0]

    print(f"Episode {episode + 1}: Friction = {friction:.3f}")

env.close()