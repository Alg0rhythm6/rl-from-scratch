# Author: Alg0rhythm6
# Date: 2026-12-25 15:39:36
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/trpo_continuous.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""
Trust Region Policy Optimization (TRPO) for continuous actions.

A Gaussian policy, GAE advantages, a natural gradient direction from conjugate gradient, and a
backtracking line search that enforces the KL constraint. The whole algorithm is in this file, so
it can be read on its own; `trpo.py` is the discrete version.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Independent, Normal, kl_divergence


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


class ValueNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states):
        return self.net(states).squeeze(-1)


class TRPOContinuous:
    """
    TRPO for continuous actions, with native support for vectorised environments.

    Pass the whole batch of N environments at every step; data is stored as (T, N, ...) and GAE
    runs backwards over T with a separate accumulator per environment. A single environment
    without the N dimension works too.

    Actions are not clipped. Clip them only when calling env.step() and store the raw action,
    otherwise its log-probability would not match the sampled one.
    """

    KEYS = ("state", "action", "reward", "next_state", "terminated", "episode_end")

    def __init__(self, state_dim, action_dim, hidden_dim=64, kl_constraint=0.01, gamma=0.99,
                 lmbda=0.95, critic_lr=1e-3, critic_epochs=10, cg_iters=10, cg_damping=0.1,
                 backtrack_ratio=0.5, line_search_steps=15, device="cpu"):
        self.device = torch.device(device)
        self.actor = GaussianPolicyNetwork(state_dim, hidden_dim, action_dim).to(self.device)
        self.critic = ValueNetwork(state_dim, hidden_dim).to(self.device)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.lmbda = lmbda
        self.kl_constraint = kl_constraint        # trust region size (delta)
        self.critic_epochs = critic_epochs
        self.cg_iters = cg_iters
        self.cg_damping = cg_damping              # solve with H + damping * I for stability
        self.backtrack_ratio = backtrack_ratio
        self.line_search_steps = line_search_steps
        self.clear_trajectory()

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def take_action(self, state, explore=True):
        """state: (state_dim,) or (N, state_dim). Returns a NumPy action or a batch of N."""
        dist = self.actor(torch.as_tensor(state, dtype=torch.float32, device=self.device))
        action = dist.sample() if explore else dist.mode
        return action.cpu().numpy()

    def store_transition(self, state, action, reward, next_state, terminated, episode_end=None):
        """
        Store one time step (each argument has a leading N dimension with N environments).

        terminated:  true termination; masks V(s').
        episode_end: terminated or truncated; stops GAE from crossing episodes.
        next_state:  the state actually reached, not the first state of an auto-reset episode.
        """
        if episode_end is None:
            episode_end = terminated
        values = (state, action, reward, next_state, terminated, episode_end)
        for key, value in zip(self.KEYS, values):
            self.trajectory[key].append(value)

    def clear_trajectory(self):
        self.trajectory = {key: [] for key in self.KEYS}

    def _load_trajectory(self):
        def to_tensor(key):
            # Going through NumPy avoids the slow path for lists of arrays.
            return torch.as_tensor(np.asarray(self.trajectory[key]), dtype=torch.float32,
                                   device=self.device)

        self.states = to_tensor("state")                         # (T, N, state_dim)
        self.actions = to_tensor("action")                       # (T, N, action_dim)
        self.rewards = to_tensor("reward")                       # (T, N)
        self.next_states = to_tensor("next_state")               # (T, N, state_dim)
        self.terminated = to_tensor("terminated")                # (T, N)
        self.episode_ends = to_tensor("episode_end")             # (T, N)

    # ------------------------------------------------------------------ critic and GAE
    @torch.no_grad()
    def compute_advantages(self):
        """Return (raw GAE advantages, TD targets for the critic)."""
        next_values = self.critic(self.next_states)
        td_targets = self.rewards + self.gamma * next_values * (1 - self.terminated)
        deltas = td_targets - self.critic(self.states)

        advantages = torch.zeros_like(deltas)
        running = torch.zeros_like(deltas[0])                    # one accumulator per environment
        for t in reversed(range(len(deltas))):
            running = deltas[t] + self.gamma * self.lmbda * running * (1 - self.episode_ends[t])
            advantages[t] = running
        return advantages, td_targets

    def update_critic(self, td_targets):
        for _ in range(self.critic_epochs):
            loss = F.mse_loss(self.critic(self.states), td_targets)
            self.critic_optimizer.zero_grad()
            loss.backward()
            self.critic_optimizer.step()
        return loss.item()

    # ------------------------------------------------------------------ actor
    def surrogate(self, actor, advantages):
        ratio = torch.exp(actor(self.states).log_prob(self.actions) - self.old_log_probs)
        return (ratio * advantages).mean()

    def mean_kl(self, actor):
        return kl_divergence(self.old_dist, actor(self.states)).mean()      # KL(old || new)

    def _flat_grad(self, output, **kwargs):
        grads = torch.autograd.grad(output, self.actor.parameters(), **kwargs)
        return torch.cat([grad.reshape(-1) for grad in grads])

    def hessian_vector_product(self, vector):
        """(H + damping * I) v, where H is the Hessian of the KL. H is never built explicitly."""
        kl_grad = self._flat_grad(self.mean_kl(self.actor), create_graph=True)
        return self._flat_grad(kl_grad @ vector) + self.cg_damping * vector

    def conjugate_gradient(self, b):
        """Approximately solve H x = b."""
        x = torch.zeros_like(b)
        residual = b.clone()
        direction = b.clone()
        rr = residual @ residual
        for _ in range(self.cg_iters):
            hvp = self.hessian_vector_product(direction)
            step = rr / (direction @ hvp + 1e-8)
            x += step * direction
            residual -= step * hvp
            new_rr = residual @ residual
            if new_rr < 1e-10:
                break
            direction = residual + (new_rr / rr) * direction
            rr = new_rr
        return x

    @torch.no_grad()
    def line_search(self, full_step, advantages):
        """Shrink the step until the surrogate improves and the KL constraint holds."""
        old_params = nn.utils.parameters_to_vector(self.actor.parameters())
        old_objective = self.surrogate(self.actor, advantages)
        candidate = copy.deepcopy(self.actor)
        for i in range(self.line_search_steps):
            new_params = old_params + self.backtrack_ratio ** i * full_step
            nn.utils.vector_to_parameters(new_params, candidate.parameters())
            if (self.surrogate(candidate, advantages) > old_objective
                    and self.mean_kl(candidate) < self.kl_constraint):
                return new_params
        return old_params

    def update_actor(self, advantages):
        with torch.no_grad():
            self.old_dist = self.actor(self.states)
            self.old_log_probs = self.old_dist.log_prob(self.actions)

        objective = self.surrogate(self.actor, advantages)
        direction = self.conjugate_gradient(self._flat_grad(objective))     # H^-1 g
        shs = direction @ self.hessian_vector_product(direction)
        max_step = torch.sqrt(2 * self.kl_constraint / (shs + 1e-8))
        new_params = self.line_search(max_step * direction, advantages)
        nn.utils.vector_to_parameters(new_params, self.actor.parameters())

        with torch.no_grad():
            # Report the improvement: the old objective is always ~0 for normalised advantages.
            return (self.surrogate(self.actor, advantages) - objective).item()

    # ------------------------------------------------------------------ entry points
    def update(self):
        """Update from the stored trajectory, then forget it (on-policy)."""
        self._load_trajectory()
        advantages, td_targets = self.compute_advantages()       # uses the critic before its update
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        critic_loss = self.update_critic(td_targets)
        improvement = self.update_actor(advantages)
        self.clear_trajectory()
        return improvement, critic_loss

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, state):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
