import gymnasium as gym

env = gym.make("Ant-v5")

floor_id = env.unwrapped.model.geom("floor").id
model = env.unwrapped.model

model.geom_priority[floor_id] = 1
model.geom_friction[floor_id, 0] = 0.3

obs, info = env.reset(seed=42)

# Advance simulation until contacts are available
for step in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    contacts = env.unwrapped.data.contact

    for contact in contacts:
        if floor_id in (contact.geom1, contact.geom2):
            print("Floor sliding friction:", model.geom_friction[floor_id, 0])
            print("Effective contact friction:", contact.friction)
            env.close()
            exit()

    if terminated or truncated:
        break

print("No floor contact detected.")
env.close()