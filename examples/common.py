# Author: Alg0rhythm6
# Date: 2026-12-26 00:24:24
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/common.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Helpers shared by the example scripts. Import this module before importing `rl`."""

import argparse
import copy
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))       # make the `rl` package importable from any directory


def make_run_name(prefix):
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"


def save_model(state_dict, run_name):
    path = ROOT / "models" / f"{run_name}.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(state_dict, path)
    print(f"Model saved: {path}", flush=True)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def add_common_args(parser, val_episodes=10, eval_episodes=10):
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-episodes", type=positive_int, default=val_episodes,
                        help="episodes per validation during training")
    parser.add_argument("--eval-episodes", type=positive_int, default=eval_episodes,
                        help="test episodes after training")
    parser.add_argument("--render", action="store_true", help="show the test episodes in a window")


def evaluate(env_name, policy, episodes=10, render=False, seed=1000, verbose=True, **env_kwargs):
    """Run `policy` (a function from state to action) and return the mean episode reward."""
    env = gym.make(env_name, render_mode="human" if render else None, **env_kwargs)
    scores = []
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            total_reward, done = 0.0, False
            while not done:
                state, reward, terminated, truncated, _ = env.step(policy(state))
                total_reward += float(reward)
                done = terminated or truncated
            scores.append(total_reward)
            if verbose:
                print(f"Test episode {episode + 1}: {total_reward:.1f}", flush=True)
    finally:
        env.close()
    if verbose:
        print(f"Test average: {np.mean(scores):.1f} ± {np.std(scores):.1f}", flush=True)
    return float(np.mean(scores))


class BestCheckpoint:
    """
    Remembers the parameters with the best validation score.

    Policies can collapse late in training, so the last parameters are often not the best ones.
    `score_fn()` must evaluate the current greedy policy of `agent`.
    """

    def __init__(self, agent, score_fn):
        self.agent = agent
        self.score_fn = score_fn
        self.score = -float("inf")
        self.state = None

    def update(self):
        score = self.score_fn()
        if score > self.score:
            self.score, self.state = score, copy.deepcopy(self.agent.state_dict())
        return score

    def restore(self):
        self.agent.load_state_dict(self.state)
        print(f"Best validation score: {self.score:.1f}", flush=True)


def train_dqn(agent, env_name, episodes, seed, score_fn, warmup_steps=1000, update_every=1,
              target_update_every=None, eval_every=25):
    """
    Training loop shared by the DQN variants.

    `eval_every` counts episodes; the other intervals count environment steps.
    """
    best = BestCheckpoint(agent, score_fn)
    env = gym.make(env_name)
    recent_rewards = deque(maxlen=100)
    total_steps = 0
    try:
        with tqdm(range(episodes), desc="Training", unit="ep", mininterval=0.5) as progress:
            for episode in progress:
                agent.anneal_beta(episode / max(episodes - 1, 1))
                state, _ = env.reset(seed=seed + episode)
                episode_reward, done = 0.0, False
                while not done:
                    action = agent.take_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    # Only true termination stops bootstrapping; a time limit does not.
                    agent.store_transition(state, action, reward, next_state, terminated)
                    state = next_state
                    episode_reward += float(reward)
                    done = terminated or truncated
                    total_steps += 1
                    if total_steps >= warmup_steps and total_steps % update_every == 0:
                        agent.update()
                    if target_update_every and total_steps % target_update_every == 0:
                        agent.update_target_network()
                recent_rewards.append(episode_reward)
                if (episode + 1) % eval_every == 0 or episode + 1 == episodes:
                    best.update()
                progress.set_postfix(Avg100=f"{np.mean(recent_rewards):.1f}",
                                     Best=f"{best.score:.1f}", refresh=False)
    finally:
        env.close()
    best.restore()
