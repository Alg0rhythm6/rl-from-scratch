# Author: Alg0rhythm6
# Date: 2026-10-28 15:46:01
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/q_learning.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Tabular Q-learning."""

import torch


class QLearning:
    def __init__(self, state_size, action_size, alpha=0.1, gamma=0.99, epsilon=0.1):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = torch.zeros((state_size, action_size))

    def select_action(self, state, explore=True):
        if explore and torch.rand(1).item() < self.epsilon:
            return torch.randint(0, self.Q.size(1), (1,)).item()

        # Break ties at random. Otherwise the all-zero initial table always picks action 0.
        q_values = self.Q[state]
        best_actions = torch.nonzero(q_values == q_values.max(), as_tuple=True)[0]
        index = torch.randint(0, best_actions.numel(), (1,)).item()
        return best_actions[index].item()

    def update_q(self, state, action, reward, next_state, terminated):
        target = reward
        if not terminated:
            target += self.gamma * self.Q[next_state].max().item()
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])

    def learn(self, state, action, reward, next_state, terminated):
        """Learn from one real environment step."""
        self.update_q(state, action, reward, next_state, terminated)

    def train(self, env, episodes, log_interval=100):
        episode_rewards = []
        for episode in range(1, episodes + 1):
            state, _ = env.reset()
            done = False
            episode_reward = 0.0
            while not done:
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                self.learn(state, action, reward, next_state, terminated)
                episode_reward += reward
                state = next_state
                done = terminated or truncated
            episode_rewards.append(episode_reward)
            if log_interval and (episode % log_interval == 0 or episode == episodes):
                recent = episode_rewards[-log_interval:]
                print(f"Episode {episode}/{episodes} | "
                      f"average reward (last {len(recent)}): {sum(recent) / len(recent):.3f}")
        return episode_rewards
