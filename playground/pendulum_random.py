"""Watch random actions on Pendulum-v1."""

import gymnasium as gym

env = gym.make("Pendulum-v1", render_mode="human")
state, _ = env.reset()
for _ in range(1000):
    state, reward, terminated, truncated, _ = env.step(env.action_space.sample())
    if terminated or truncated:
        state, _ = env.reset()
env.close()
