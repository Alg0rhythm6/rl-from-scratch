# Author: Alg0rhythm6
# Date: 2026-12-26 00:24:24
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/tests/test_algorithms.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Checks for the parts that fail silently: targets, masking, sampling and the KL constraint."""

import numpy as np
import pytest
import torch
from torch.distributions import kl_divergence

from rl.a2c import A2C, n_step_targets
from rl.double_dqn import DoubleDQN
from rl.dqn import DQN, ReplayBuffer
from rl.dueling_dqn import DuelingDQN
from rl.dyna_q import DynaQ
from rl.reinforce import REINFORCE
from rl.sac import SAC
from rl.trpo import TRPO
from rl.trpo_continuous import TRPOContinuous


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
    np.random.seed(0)


def test_n_step_targets_match_definition():
    T, n, gamma = 8, 3, 0.9
    rewards, next_values = torch.rand(T), torch.rand(T)
    for terminated in (0.0, 1.0):
        dones = torch.zeros(T)
        dones[-1] = terminated
        expected = []
        for t in range(T):
            end = min(t + n, T)
            value = sum(gamma ** (k - t) * rewards[k] for k in range(t, end))
            expected.append(value + gamma ** (end - t) * next_values[end - 1] * (1 - dones[end - 1]))
        actual = n_step_targets(rewards, next_values, dones, gamma, n)
        assert torch.allclose(actual, torch.stack(expected))


@pytest.mark.parametrize("agent_class", [A2C, REINFORCE])
def test_policy_gradient_agents_sample_from_the_policy(agent_class):
    agent = agent_class(4, 2)
    state = np.ones(4, dtype=np.float32)
    network = agent.actor if agent_class is A2C else agent.policy
    expected = torch.softmax(network(torch.as_tensor(state)), dim=-1)[1].item()
    observed = np.mean([agent.take_action(state) for _ in range(3000)])
    assert abs(observed - expected) < 0.04
    assert len({agent.take_action(state, explore=False) for _ in range(20)}) == 1


def test_dyna_q_uses_planning_steps():
    agent = DynaQ(2, 1, planning_steps=7)
    calls = []
    agent.update_q = lambda *args: calls.append(args)
    agent.learn(0, 0, 1.0, 1, True)
    assert len(calls) == 1 + 7


def test_prioritised_buffer_prefers_large_errors_and_wraps():
    buffer = ReplayBuffer(capacity=4, priority=True)
    for i in range(6):
        buffer.push(np.array([i]), 0, 0.0, np.array([i]), False)
    assert len(buffer) == 4
    assert sorted(int(item[0][0]) for item in buffer.buffer) == [2, 3, 4, 5]
    buffer.update_priorities(np.arange(4), np.array([0.01, 0.01, 0.01, 10.0]))
    indices = buffer.sample(1000)[5]
    assert np.mean(indices == 3) > 0.9


@pytest.mark.parametrize("agent_class", [DoubleDQN, DuelingDQN])
def test_torchrl_replay_is_prioritised(agent_class):
    agent = agent_class(4, 2, batch_size=32)
    for i in range(64):
        agent.store_transition(np.full(4, i / 64, dtype=np.float32), i % 2, 1.0, np.zeros(4), i == 63)
    assert agent.update() is not None
    batch = agent.replay_buffer.sample()
    batch["td_error"] = torch.where(batch["index"] == batch["index"][0], 1000.0, 1e-3)
    favourite = batch["index"][0].item()
    agent.replay_buffer.update_tensordict_priority(batch)
    counts = torch.cat([agent.replay_buffer.sample()["index"].reshape(-1) for _ in range(20)])
    assert (counts == favourite).float().mean() > 0.3          # uniform sampling gives 1/64


@pytest.mark.parametrize("agent_class", [DQN, DoubleDQN, DuelingDQN])
def test_dqn_learns_terminal_rewards(agent_class):
    """With done=True the target is just the reward, so Q(s, a) must converge to it."""
    agent = agent_class(2, 2, batch_size=32)
    state = np.ones(2, dtype=np.float32)
    for i in range(64):
        agent.store_transition(state, i % 2, float(i % 2), state * 100, True)
    for _ in range(400):
        agent.update()
    q = agent.q_network(torch.ones(1, 2))[0]
    assert torch.allclose(q, torch.tensor([0.0, 1.0]), atol=0.05)


@pytest.mark.parametrize("agent_class", [TRPO, TRPOContinuous])
@pytest.mark.parametrize("num_envs", [None, 4])
def test_trpo_gae_and_kl(agent_class, num_envs):
    T, state_dim, action_dim = 40, 3, 2
    batch = () if num_envs is None else (num_envs,)
    agent = agent_class(state_dim, action_dim)
    rng = np.random.default_rng(0)
    states = rng.normal(size=(T, *batch, state_dim))
    next_states = rng.normal(size=(T, *batch, state_dim))
    rewards = rng.normal(size=(T, *batch))
    terminated = rng.random((T, *batch)) < 0.05
    ends = terminated | (rng.random((T, *batch)) < 0.1)
    for t in range(T):
        agent.store_transition(states[t], agent.take_action(states[t]), rewards[t],
                               next_states[t], terminated[t], ends[t])

    # Reference: plain GAE, one environment at a time.
    with torch.no_grad():
        v = agent.critic(torch.as_tensor(states, dtype=torch.float32)).numpy().reshape(T, -1)
        nv = agent.critic(torch.as_tensor(next_states, dtype=torch.float32)).numpy().reshape(T, -1)
    r, d, e = (x.reshape(T, -1) for x in (rewards, terminated, ends))
    expected = np.zeros_like(v)
    for n in range(v.shape[1]):
        running = 0.0
        for t in reversed(range(T)):
            delta = r[t, n] + agent.gamma * nv[t, n] * (not d[t, n]) - v[t, n]
            running = delta + agent.gamma * agent.lmbda * running * (not e[t, n])
            expected[t, n] = running
    agent._load_trajectory()
    actual = agent.compute_advantages()[0].numpy().reshape(T, -1)
    assert np.allclose(actual, expected, atol=1e-4)

    old_policy = agent.actor(agent.states)
    improvement, _ = agent.update()
    kl = kl_divergence(old_policy, agent.actor(agent.states)).mean().item()
    assert improvement > 0
    assert 0 < kl < agent.kl_constraint


def test_sac_log_prob_and_update():
    agent = SAC(3, 2, action_bound=2.0, batch_size=16)
    states = torch.randn(5, 3)
    torch.manual_seed(1)
    actions, log_prob = agent.actor(states)
    assert actions.abs().max() <= 2.0
    # Reference via the direct (less stable) formula.
    features = agent.actor.features(states)
    std = torch.nn.functional.softplus(agent.actor.std(features)) + 1e-6
    squashed = actions / 2.0
    normal = torch.distributions.Normal(agent.actor.mu(features), std)
    reference = (normal.log_prob(torch.atanh(squashed)) - torch.log(1 - squashed ** 2)).sum(-1, True)
    assert torch.allclose(log_prob, reference, atol=1e-2)

    for _ in range(16):
        agent.store_transition(np.zeros(3), agent.take_action(np.zeros(3)), 1.0, np.zeros(3), False)
    assert all(torch.isfinite(value) for value in agent.update().values())
