# Author: Alg0rhythm6
# Date: 2026-12-14 13:50:39
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/cartpole_trpo.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test TRPO (discrete actions) on CartPole-v1."""

import argparse

import gymnasium as gym
import torch

from common import add_common_args, evaluate, make_run_name, save_model
from rl.trpo import TRPO
from trpo_common import add_trpo_args, train_trpo

ENV_NAME = "CartPole-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_trpo_args(parser, iterations=200)
    add_common_args(parser)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)        # faster than many threads for networks this small
    env = gym.make(ENV_NAME)
    agent = TRPO(env.observation_space.shape[0], env.action_space.n)
    target = env.spec.reward_threshold
    env.close()

    def policy(state):
        return agent.take_action(state, explore=False)

    def score():
        return evaluate(ENV_NAME, policy, args.val_episodes, seed=args.seed + 20_000, verbose=False)

    run_name = make_run_name("cartpole_trpo")
    train_trpo(agent, ENV_NAME, args, run_name, score, target=target)
    save_model(agent.state_dict(), run_name)
    evaluate(ENV_NAME, policy, args.eval_episodes, args.render, seed=args.seed + 10_000)


if __name__ == "__main__":
    main()
