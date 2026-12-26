# Author: Alg0rhythm6
# Date: 2026-12-25 15:39:36
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/trpo_continuous.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""TRPO for continuous actions: the same algorithm as `TRPO` with a Gaussian policy."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal

from rl.trpo import TRPO


class GaussianPolicyNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.std = nn.Linear(hidden_dim, action_dim)

    def forward(self, states):
        features = self.features(states)
        std = F.softplus(self.std(features)) + 1e-5
        # Independent sums log_prob and KL over the action dimensions.
        return Independent(Normal(self.mu(features), std), 1)


class TRPOContinuous(TRPO):
    """
    Actions are not clipped. Clip them only when calling env.step() and store the raw action,
    otherwise its log-probability would not match the sampled one.
    """

    policy_class = GaussianPolicyNetwork
    action_dtype = torch.float32
