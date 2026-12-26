# Author: Alg0rhythm6
# Date: 2026-11-03 18:59:13
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/dqn.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Single-network DQN with a hand-written (optionally prioritised) replay buffer."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ReplayBuffer:
    """Ring buffer. With `priority=True` it samples proportionally to |TD error| ** alpha."""

    def __init__(self, capacity=10_000, priority=False, alpha=0.6, beta=0.4, eps=1e-6):
        self.capacity = capacity
        self.priority = priority
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float64)
        self.pos = 0

    def __len__(self):
        return len(self.buffer)

    def push(self, state, action, reward, next_state, done):
        transition = (state, action, reward, next_state, done)
        # New transitions get the largest priority so each is likely to be replayed at least once.
        self.priorities[self.pos] = self.priorities[:len(self.buffer)].max() if self.buffer else 1.0
        if self.pos >= len(self.buffer):
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        size = len(self.buffer)
        if size == 0:
            raise ValueError("The replay buffer is empty")

        if self.priority:
            scaled = self.priorities[:size] ** self.alpha
            probs = scaled / scaled.sum()
            indices = np.random.choice(size, batch_size, p=probs)
            # Importance sampling corrects the bias of non-uniform sampling.
            weights = (size * probs[indices]) ** (-self.beta)
            weights = (weights / (size * probs.min()) ** (-self.beta)).astype(np.float32)
        else:
            indices = np.random.choice(size, batch_size, replace=size < batch_size)
            weights = np.ones(batch_size, dtype=np.float32)

        states, actions, rewards, next_states, dones = zip(*(self.buffer[i] for i in indices))
        return (np.stack(states), np.asarray(actions), np.asarray(rewards),
                np.stack(next_states), np.asarray(dones), indices, weights)

    def update_priorities(self, indices, td_errors):
        self.priorities[indices] = np.abs(td_errors) + self.eps


class QNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, action_size),
        )

    def forward(self, states):
        return self.net(states)


class DQN:
    """No target network: the online network also computes the bootstrap target."""

    def __init__(self, state_size, action_size, hidden_size=128, lr=1e-3, gamma=0.99,
                 buffer_size=10_000, batch_size=64, priority=False, alpha=0.6, beta=0.4,
                 device="cpu"):
        self.device = torch.device(device)
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.initial_beta = beta
        self.q_network = QNetwork(state_size, action_size, hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size, priority, alpha, beta)

    @torch.no_grad()
    def take_action(self, state, epsilon=0.1):
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.action_size))
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return self.q_network(state).argmax().item()

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def anneal_beta(self, progress):
        """Move beta linearly from its initial value to 1 as progress goes from 0 to 1."""
        self.replay_buffer.beta = self.initial_beta + progress * (1.0 - self.initial_beta)

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, indices, weights = \
            self.replay_buffer.sample(self.batch_size)

        def to_tensor(x, dtype=torch.float32):
            return torch.as_tensor(x, dtype=dtype, device=self.device)

        states, next_states = to_tensor(states), to_tensor(next_states)
        actions = to_tensor(actions, torch.int64).unsqueeze(1)
        rewards, dones, weights = to_tensor(rewards), to_tensor(dones), to_tensor(weights)

        q_values = self.q_network(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_q_values = self.q_network(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_q_values * (1 - dones)

        loss = (weights * F.mse_loss(q_values, targets, reduction="none")).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.replay_buffer.priority:
            td_errors = (targets - q_values).detach().cpu().numpy()
            self.replay_buffer.update_priorities(indices, td_errors)
        return loss.item()

    def state_dict(self):
        return self.q_network.state_dict()

    def load_state_dict(self, state):
        self.q_network.load_state_dict(state)
