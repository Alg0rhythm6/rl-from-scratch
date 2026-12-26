# Author: Alg0rhythm6
# Date: 2026-10-30 14:39:45
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/rl/a3c.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Asynchronous Advantage Actor-Critic (A3C) with CPU worker processes."""

import copy
from collections import deque
from queue import Empty

import gymnasium as gym
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    """Shared features with separate heads for action logits and state value."""

    def __init__(self, state_size, action_size, hidden_size=128):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_size, hidden_size), nn.ReLU())
        self.actor = nn.Linear(hidden_size, action_size)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, states):
        features = self.shared(states)
        return self.actor(features), self.critic(features).squeeze(-1)

    @torch.no_grad()
    def take_action(self, state, explore=True):
        state = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        logits, _ = self(state)
        if explore:
            return Categorical(logits=logits).sample().item()
        return logits.argmax(dim=-1).item()


class SharedAdam(optim.Adam):
    """Adam whose state (step count and both moments) is also shared between processes."""

    def __init__(self, params, lr=1e-3):
        super().__init__(params, lr=lr, foreach=False)
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                state["step"] = torch.zeros(())
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
                for tensor in state.values():
                    tensor.share_memory_()


def rollout_loss(model, states, actions, rewards, next_state, terminated, gamma):
    """n-step actor-critic loss for one rollout that does not cross a reset."""
    states = torch.as_tensor(np.asarray(states), dtype=torch.float32)
    actions = torch.as_tensor(actions, dtype=torch.long)

    # Bootstrap unless the episode truly terminated; a time-limit truncation still bootstraps.
    with torch.no_grad():
        if terminated:
            target = torch.zeros(())
        else:
            next_state = torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0)
            _, next_value = model(next_state)
            target = next_value.squeeze(0)
        returns = []
        for reward in reversed(rewards):
            target = reward + gamma * target
            returns.append(target)
        returns = torch.stack(returns[::-1])

    logits, values = model(states)
    policy = Categorical(logits=logits)
    advantages = returns - values

    # The advantage is only a weight for the actor: no gradient flows to the critic through it.
    actor_loss = -(policy.log_prob(actions) * advantages.detach()).mean()
    critic_loss = advantages.square().mean()
    entropy = policy.entropy().mean()
    return actor_loss + 0.5 * critic_loss - 0.01 * entropy


def worker(
    worker_id, global_model, optimizer, update_lock, episode_counter,
    results, env_id, episodes, rollout_steps, gamma, hidden_size, seed,
):
    # One compute thread per process, so workers do not compete for every core.
    torch.set_num_threads(1)
    torch.manual_seed(seed + worker_id)
    env = gym.make(env_id)
    local_model = ActorCritic(
        env.observation_space.shape[0], env.action_space.n, hidden_size
    )
    first_episode = True

    try:
        while True:
            # Claim one episode. All workers together run `episodes` episodes.
            with episode_counter.get_lock():
                if episode_counter.value >= episodes:
                    break
                episode_counter.value += 1
                episode_id = episode_counter.value

            state, _ = env.reset(seed=seed + worker_id if first_episode else None)
            first_episode = False
            total_reward = 0.0
            episode_done = False

            while not episode_done:
                # Pull: take a consistent snapshot of the global parameters.
                with update_lock:
                    local_model.load_state_dict(global_model.state_dict())

                states, actions, rewards = [], [], []
                for _ in range(rollout_steps):
                    action = local_model.take_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    states.append(state)
                    actions.append(action)
                    rewards.append(float(reward))
                    total_reward += reward
                    state = next_state
                    episode_done = terminated or truncated
                    if episode_done:
                        break

                # Sampling and backpropagation are local and do not hold the lock.
                loss = rollout_loss(
                    local_model, states, actions, rewards, state, terminated, gamma
                )
                local_model.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=40.0)

                # Push: apply the local gradients to the shared parameters and Adam state.
                # The lock only covers the write; workers never wait for each other to finish sampling.
                with update_lock:
                    optimizer.zero_grad(set_to_none=True)
                    for local_param, global_param in zip(
                        local_model.parameters(), global_model.parameters()
                    ):
                        global_param.grad = local_param.grad.detach().clone()
                    optimizer.step()

            results.put((episode_id, worker_id, float(total_reward)))
    finally:
        env.close()


def train(
    episodes=1000, num_workers=4, rollout_steps=20, lr=1e-3, gamma=0.99,
    hidden_size=128, seed=42, env_id="CartPole-v1", log_interval=50, on_log=None,
):
    """
    Train on CPU processes. The calling script needs an `if __name__ == "__main__"` guard.

    `on_log(model)` is called every `log_interval` episodes with a private copy of the parameters.
    """
    if min(episodes, num_workers, rollout_steps, hidden_size, log_interval) <= 0:
        raise ValueError("episodes, num_workers, rollout_steps, hidden_size and log_interval must be positive")
    if lr <= 0 or not 0 <= gamma <= 1:
        raise ValueError("lr must be positive and gamma must be in [0, 1]")

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    env = gym.make(env_id)
    try:
        if not isinstance(env.action_space, gym.spaces.Discrete) or len(
            env.observation_space.shape
        ) != 1:
            raise ValueError("Only 1-D observations and discrete actions are supported")
        global_model = ActorCritic(
            env.observation_space.shape[0], env.action_space.n, hidden_size
        )
    finally:
        env.close()

    snapshot = copy.deepcopy(global_model)
    global_model.share_memory()
    optimizer = SharedAdam(global_model.parameters(), lr=lr)

    # Use spawn explicitly: it works on every platform and leaves the global default alone.
    ctx = mp.get_context("spawn")
    update_lock = ctx.Lock()
    episode_counter = ctx.Value("i", 0)
    results = ctx.Queue()
    processes = [
        ctx.Process(
            target=worker,
            args=(
                worker_id, global_model, optimizer, update_lock, episode_counter,
                results, env_id, episodes, rollout_steps, gamma, hidden_size, seed,
            ),
        )
        for worker_id in range(num_workers)
    ]
    recent_rewards = deque(maxlen=100)
    completed = 0

    try:
        for process in processes:
            process.start()
        while completed < episodes:
            try:
                episode_id, worker_id, reward = results.get(timeout=1.0)
            except Empty:
                failed = [p for p in processes if p.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"A worker failed with exit code {failed[0].exitcode}")
                if all(not p.is_alive() for p in processes):
                    raise RuntimeError("All workers exited before training finished")
                continue

            completed += 1
            recent_rewards.append(reward)
            if completed % log_interval == 0 or completed == episodes:
                average = sum(recent_rewards) / len(recent_rewards)
                print(
                    f"Completed {completed}/{episodes} | Worker {worker_id} | "
                    f"Episode {episode_id} | Reward {reward:.0f} | Avg100 {average:.1f}",
                    flush=True,
                )
                if on_log is not None:
                    with update_lock:
                        snapshot.load_state_dict(global_model.state_dict())
                    on_log(snapshot)

        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"A worker failed with exit code {process.exitcode}")
    finally:
        # Clean up the remaining processes after Ctrl+C or a worker failure.
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            if process.pid is not None:
                process.join()
        results.close()
        results.join_thread()

    global_model.eval()
    return global_model
