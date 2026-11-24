import gymnasium as gym
import numpy as np
from gymnasium import spaces

class FrictionObservationWrapper(gym.Wrapper):

    def __init__(self, env, min_friction=0.3, max_friction=2.0):
        super().__init__(env)

        self.min_friction=min_friction
        self.max_friction=max_friction

        model = self.env.unwrapped.model
        self.floor_id = model.geom("floor").id
        model.geom_priority[self.floor_id] = 1

        # Og obv limits
        original_low = self.observation_space.low
        original_high = self.observation_space.high

        #add friction as one extra obv
        self.observation_space = spaces.Box(
            low = np.concatenate([
                original_low, [min_friction]
            ]),
            high = np.concatenate([
                original_high, [max_friction]
            ]),
            dtype=np.float64
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)

        self.current_friction = self.np_random.uniform(
            self.min_friction,
            self.max_friction
        )

        model = self.env.unwrapped.model
        model.geom_friction[self.floor_id, 0] = self.current_friction

        return self.add_friction(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        return (
            self.add_friction(obs),
            reward,
            terminated,
            truncated,
            info
        )

    def add_friction(self, obs):
        return np.concatenate([
            obs,
            [self.current_friction]
        ])