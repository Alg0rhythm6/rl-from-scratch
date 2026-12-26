# Author: Alg0rhythm6
# Date: 2026-11-03 18:58:47
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/dueling_dqn.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Dueling DQN: Double DQN whose network splits Q into state value and action advantage."""

import torch.nn as nn

from rl.double_dqn import DoubleDQN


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


class DuelingDQN(DoubleDQN):
    network_class = DuelingQNetwork
