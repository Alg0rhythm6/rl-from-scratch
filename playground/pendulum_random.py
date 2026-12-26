# Author: Alg0rhythm6
# Date: 2026-12-14 19:10:13
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/playground/pendulum_random.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Watch random actions on Pendulum-v1."""

import gymnasium as gym

env = gym.make("Pendulum-v1", render_mode="human")
state, _ = env.reset()
for _ in range(1000):
    state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        state, _ = env.reset()
env.close()
