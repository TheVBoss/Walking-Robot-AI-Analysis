import gymnasium as gym
import numpy as np

class FrictionRandomisationWrapper(gym.Wrapper):

    def __init__(self, env, min_friction=0.3, max_friction=2.0):
        super().__init__(env)

        self.min_friction = min_friction
        self.max_friction = max_friction

        self.floor_id = self.env.unwrapped.model.geom("floor").id

        # Ensure the floor's friction controls the contact
        self.env.unwrapped.model.geom_priority[self.floor_id] = 1

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        friction = self.np_random.uniform(
            self.min_friction,
            self.max_friction
        )

        

        self.env.unwrapped.model.geom_friction[self.floor_id, 0] = friction

        self.current_friction = float(friction)
        info["ground_friction"] = self.current_friction

        return obs, info