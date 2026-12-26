# Author: Alg0rhythm6
# Date: 2026-12-23 17:02:17
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/sac.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Soft Actor-Critic (SAC) with twin critics and automatic temperature tuning."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributions import Normal
from torchrl.data import LazyTensorStorage, ReplayBuffer


class Actor(nn.Module):
    """Tanh-squashed Gaussian policy."""

    def __init__(self, state_dim, action_dim, action_bound, hidden_dim=256):
        super().__init__()
        self.action_bound = action_bound
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.std = nn.Linear(hidden_dim, action_dim)

    def forward(self, states, deterministic=False):
        features = self.features(states)
        mu = self.mu(features)
        if deterministic:
            return torch.tanh(mu) * self.action_bound, None

        dist = Normal(mu, F.softplus(self.std(features)) + 1e-6)
        u = dist.rsample()
        # Change of variables for tanh: log(1 - tanh(u)^2), written in a numerically stable form.
        # The constant log(action_bound) is left out, so entropy is that of the unscaled action.
        log_prob = dist.log_prob(u) - 2 * (math.log(2) - u - F.softplus(-2 * u))
        return torch.tanh(u) * self.action_bound, log_prob.sum(dim=-1, keepdim=True)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states, actions):
        return self.net(torch.cat([states, actions], dim=-1))


class SAC:
    def __init__(self, state_dim, action_dim, action_bound=1.0, target_entropy=None,
                 hidden_dim=256, actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4, initial_alpha=0.01,
                 tau=0.005, gamma=0.99, buffer_size=1_000_000, batch_size=256, device="cpu"):
        self.device = torch.device(device)
        self.target_entropy = -float(action_dim) if target_entropy is None else target_entropy
        self.tau = tau
        self.gamma = gamma

        self.actor = Actor(state_dim, action_dim, action_bound, hidden_dim).to(self.device)
        self.critic1 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic2 = Critic(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic1_target = copy.deepcopy(self.critic1)
        self.critic2_target = copy.deepcopy(self.critic2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=critic_lr)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=critic_lr)

        # Optimise log(alpha) so that alpha stays positive.
        self.log_alpha = torch.tensor(math.log(initial_alpha), dtype=torch.float32,
                                      requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=buffer_size, device=self.device),
            batch_size=batch_size,
        )

    @torch.no_grad()
    def take_action(self, state, explore=True):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        action, _ = self.actor(state, deterministic=not explore)
        return action.cpu().numpy()

    def store_transition(self, state, action, reward, next_state, done):
        """`done` means true termination, not a time-limit truncation."""
        self.buffer.add(TensorDict({
            "state": torch.as_tensor(state, dtype=torch.float32),
            "action": torch.as_tensor(action, dtype=torch.float32),
            "reward": torch.tensor([reward], dtype=torch.float32),
            "next_state": torch.as_tensor(next_state, dtype=torch.float32),
            "done": torch.tensor([done], dtype=torch.float32),
        }, batch_size=[]))

    @torch.no_grad()
    def compute_target(self, reward, next_state, done):
        next_action, next_log_prob = self.actor(next_state)
        next_q = torch.min(self.critic1_target(next_state, next_action),
                           self.critic2_target(next_state, next_action))
        return reward + self.gamma * (1 - done) * (next_q - self.log_alpha.exp() * next_log_prob)

    @torch.no_grad()
    def soft_update(self, net, target_net):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.lerp_(param, self.tau)

    def update(self):
        batch = self.buffer.sample()
        states, actions = batch["state"], batch["action"]
        targets = self.compute_target(batch["reward"], batch["next_state"], batch["done"])

        # Critics
        q1 = self.critic1(states, actions)
        critic1_loss = F.mse_loss(q1, targets)
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()

        critic2_loss = F.mse_loss(self.critic2(states, actions), targets)
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()

        self.soft_update(self.critic1, self.critic1_target)
        self.soft_update(self.critic2, self.critic2_target)

        # Actor. This also leaves gradients in the critics; they are zeroed before their next step.
        new_actions, log_prob = self.actor(states)
        q_new = torch.min(self.critic1(states, new_actions), self.critic2(states, new_actions))
        actor_loss = (self.log_alpha.exp().detach() * log_prob - q_new).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Temperature: raise alpha when the entropy falls below the target.
        entropy = -log_prob.detach()
        alpha_loss = (self.log_alpha.exp() * (entropy - self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return {
            "Loss/Critic1": critic1_loss.detach(),
            "Loss/Critic2": critic2_loss.detach(),
            "Loss/Actor": actor_loss.detach(),
            "Loss/Alpha": alpha_loss.detach(),
            "Train/Q": q1.detach().mean(),
            "Train/Entropy": entropy.mean(),
            "Train/Alpha": self.log_alpha.detach().exp(),
        }

    def state_dict(self):
        """Only the actor: enough to run the policy, not to resume training."""
        return self.actor.state_dict()

    def load_state_dict(self, state):
        self.actor.load_state_dict(state)
