# Author: Alg0rhythm6
# Date: 2026-11-01 16:31:49
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/cartpole_a2c.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test A2C on CartPole-v1."""

import argparse
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from common import (
    ROOT,
    BestCheckpoint,
    add_common_args,
    evaluate,
    make_run_name,
    positive_int,
    save_model,
)
from rl.a2c import A2C

ENV_NAME = "CartPole-v1"


def train(agent, episodes, seed, run_name, score_fn, eval_every=25):
    """One policy update per episode, and a validation every `eval_every` episodes."""
    best = BestCheckpoint(agent, score_fn)
    env = gym.make(ENV_NAME)
    writer = SummaryWriter(str(ROOT / "runs" / run_name))
    recent_rewards = deque(maxlen=100)
    try:
        with tqdm(range(1, episodes + 1), desc="Training", unit="ep", mininterval=0.5) as progress:
            for episode in progress:
                state, _ = env.reset(seed=seed if episode == 1 else None)
                episode_reward, done = 0.0, False
                while not done:
                    action = agent.take_action(state)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    agent.store_transition(state, action, reward, next_state, terminated)
                    state = next_state
                    episode_reward += float(reward)
                    done = terminated or truncated

                actor_loss, critic_loss = agent.update()
                recent_rewards.append(episode_reward)
                writer.add_scalar("Train/Reward", episode_reward, episode)
                writer.add_scalar("Loss/Actor", actor_loss, episode)
                writer.add_scalar("Loss/Critic", critic_loss, episode)
                if episode % eval_every == 0 or episode == episodes:
                    writer.add_scalar("Eval/Reward", best.update(), episode)
                progress.set_postfix(Avg100=f"{np.mean(recent_rewards):.1f}",
                                     Best=f"{best.score:.1f}", refresh=False)
    finally:
        env.close()
        writer.close()
    best.restore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=positive_int, default=1500)
    add_common_args(parser)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)        # faster than many threads for networks this small
    env = gym.make(ENV_NAME)
    agent = A2C(env.observation_space.shape[0], env.action_space.n)
    env.close()

    def policy(state):
        return agent.take_action(state, explore=False)

    def score():
        return evaluate(ENV_NAME, policy, args.val_episodes, seed=args.seed + 20_000, verbose=False)

    run_name = make_run_name("cartpole_a2c")
    train(agent, args.episodes, args.seed, run_name, score)
    save_model(agent.state_dict(), run_name)
    evaluate(ENV_NAME, policy, args.eval_episodes, args.render, seed=args.seed + 10_000)


if __name__ == "__main__":
    main()
