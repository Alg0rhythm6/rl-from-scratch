# Author: Alg0rhythm6
# Date: 2026-11-03 18:58:47
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/dueling_dqn.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""
Dueling DQN: a Q-network that splits Q into state value and action advantage.

Only the network differs from Double DQN. The targets are Double DQN targets and the replay buffer
is TorchRL's (prioritised) one.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torchrl.data import (
    LazyTensorStorage,
    TensorDictPrioritizedReplayBuffer,
    TensorDictReplayBuffer,
)


class DuelingQNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.advantage = nn.Linear(hidden_size, action_size)
        self.value = nn.Linear(hidden_size, 1)

    def forward(self, states):
        features = self.features(states)
        advantage = self.advantage(features)
        # Subtracting the mean makes the split into V and A unique.
        return self.value(features) + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingDQN:
    def __init__(self, state_size, action_size, hidden_size=128, lr=1e-3, gamma=0.99,
                 buffer_size=10_000, batch_size=64, priority=True, alpha=0.6, beta=0.4,
                 eps=1e-6, device="cpu"):
        self.device = torch.device(device)
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.priority = priority
        self.initial_beta = beta

        self.q_network = DuelingQNetwork(state_size, action_size, hidden_size).to(self.device)
        self.target_network = DuelingQNetwork(state_size, action_size, hidden_size).to(self.device)
        self.update_target_network()
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)

        storage = LazyTensorStorage(buffer_size, device=self.device)
        if priority:
            # alpha controls how strongly priorities matter; alpha=0 would be uniform sampling.
            self.replay_buffer = TensorDictPrioritizedReplayBuffer(
                storage=storage, batch_size=batch_size, alpha=alpha, beta=beta, eps=eps,
                priority_key="td_error",
            )
        else:
            self.replay_buffer = TensorDictReplayBuffer(storage=storage, batch_size=batch_size)

    @torch.no_grad()
    def take_action(self, state, epsilon=0.1):
        if np.random.rand() < epsilon:
            return int(np.random.randint(self.action_size))
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.q_network(state).argmax().item()

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.add(TensorDict({
            "state": torch.as_tensor(state, dtype=torch.float32),
            "action": torch.tensor([action], dtype=torch.int64),
            "reward": torch.tensor([reward], dtype=torch.float32),
            "next_state": torch.as_tensor(next_state, dtype=torch.float32),
            "done": torch.tensor([done], dtype=torch.float32),
        }, batch_size=[]))

    def anneal_beta(self, progress):
        """Move beta linearly from its initial value to 1 as progress goes from 0 to 1."""
        if self.priority:
            beta = self.initial_beta + progress * (1.0 - self.initial_beta)
            self.replay_buffer.sampler.beta = beta

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        batch = self.replay_buffer.sample().to(self.device)
        q_values = self.q_network(batch["state"]).gather(1, batch["action"])
        with torch.no_grad():
            # The online network chooses the action, the target network evaluates it.
            next_actions = self.q_network(batch["next_state"]).argmax(dim=1, keepdim=True)
            next_q_values = self.target_network(batch["next_state"]).gather(1, next_actions)
            targets = batch["reward"] + self.gamma * next_q_values * (1 - batch["done"])

        per_sample_loss = F.mse_loss(q_values, targets, reduction="none").squeeze(1)
        if self.priority:
            per_sample_loss = per_sample_loss * batch["priority_weight"]
        loss = per_sample_loss.mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.priority:
            batch["td_error"] = (targets - q_values).detach().abs().squeeze(1)
            self.replay_buffer.update_tensordict_priority(batch)
        return loss.item()

    def state_dict(self):
        return self.q_network.state_dict()

    def load_state_dict(self, state):
        self.q_network.load_state_dict(state)
        self.update_target_network()
