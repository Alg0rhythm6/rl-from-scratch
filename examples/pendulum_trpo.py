# Author: Alg0rhythm6
# Date: 2026-12-25 23:43:31
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/pendulum_trpo.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test TRPO (continuous actions) on Pendulum-v1."""

import argparse

import gymnasium as gym
import numpy as np
import torch

from common import add_common_args, evaluate, make_run_name, save_model
from rl.trpo_continuous import TRPOContinuous
from trpo_common import add_trpo_args, train_trpo

ENV_NAME = "Pendulum-v1"


def scale_reward(reward):
    """Map rewards from about [-16.3, 0] to about [-1, 1], which is easier for the critic."""
    return (reward + 8.0) / 8.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_trpo_args(parser, iterations=300)
    add_common_args(parser, val_episodes=30)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--model", help="test this saved model instead of training")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)        # faster than many threads for networks this small
    env = gym.make(ENV_NAME)
    low, high = env.action_space.low, env.action_space.high
    agent = TRPOContinuous(env.observation_space.shape[0], env.action_space.shape[0],
                           gamma=args.gamma)
    env.close()

    def clip(action):
        return np.clip(action, low, high)

    def policy(state):
        return clip(agent.take_action(state, explore=False))

    def score():
        return evaluate(ENV_NAME, policy, args.val_episodes, seed=args.seed + 20_000, verbose=False)

    if args.model:
        agent.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    else:
        run_name = make_run_name("pendulum_trpo")
        train_trpo(agent, ENV_NAME, args, run_name, score, clip, scale_reward)
        save_model(agent.state_dict(), run_name)
    evaluate(ENV_NAME, policy, args.eval_episodes, args.render, seed=args.seed + 10_000)


if __name__ == "__main__":
    main()
