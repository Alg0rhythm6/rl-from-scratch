# Author: Alg0rhythm6
# Date: 2026-11-05 14:39:11
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/cartpole_dueling_dqn.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test Dueling DQN with prioritised replay on CartPole-v1."""

import argparse

import gymnasium as gym
import numpy as np
import torch

from common import add_common_args, evaluate, make_run_name, positive_int, save_model, train_dqn
from rl.dueling_dqn import DuelingDQN

ENV_NAME = "CartPole-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=positive_int, default=800)
    parser.add_argument("--warmup-steps", type=positive_int, default=1000,
                        help="environment steps before the first update")
    add_common_args(parser)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)        # faster than many threads for networks this small
    env = gym.make(ENV_NAME)
    agent = DuelingDQN(env.observation_space.shape[0], env.action_space.n, batch_size=128)
    env.close()

    def policy(state):
        return agent.take_action(state, epsilon=0.0)

    def score():
        return evaluate(ENV_NAME, policy, args.val_episodes, seed=args.seed + 20_000, verbose=False)

    train_dqn(agent, ENV_NAME, args.episodes, args.seed, score, args.warmup_steps,
              update_every=10, target_update_every=100)
    save_model(agent.state_dict(), make_run_name("cartpole_dueling_dqn"))
    evaluate(ENV_NAME, policy, args.eval_episodes, args.render, seed=args.seed + 10_000)


if __name__ == "__main__":
    main()
