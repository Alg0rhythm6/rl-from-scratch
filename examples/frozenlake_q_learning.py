# Author: Alg0rhythm6
# Date: 2026-10-24 23:50:39
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/frozenlake_q_learning.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test tabular Q-learning on the deterministic 8x8 FrozenLake."""

import argparse
import time

import gymnasium as gym
import torch

from common import evaluate, positive_int
from rl.q_learning import QLearning

ENV_NAME = "FrozenLake-v1"
ENV_KWARGS = {"map_name": "8x8", "is_slippery": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=positive_int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true", help="show one test episode in a window")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    env = gym.make(ENV_NAME, **ENV_KWARGS)
    agent = QLearning(env.observation_space.n, env.action_space.n)
    agent.train(env, args.episodes)
    env.close()

    def policy(state):
        if args.render:
            time.sleep(0.3)
        return agent.select_action(state, explore=False)

    # The environment and the greedy policy are both (nearly) deterministic: one episode is enough.
    evaluate(ENV_NAME, policy, episodes=1, render=args.render, **ENV_KWARGS)


if __name__ == "__main__":
    main()
