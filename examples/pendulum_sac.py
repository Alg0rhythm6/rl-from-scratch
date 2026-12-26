# Author: Alg0rhythm6
# Date: 2026-12-25 15:15:39
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/pendulum_sac.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test SAC on Pendulum-v1."""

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
from rl.sac import SAC

ENV_NAME = "Pendulum-v1"


def train(agent, args, run_name, score_fn):
    """One update per environment step after `warmup` random steps. Restores the best actor."""
    env = gym.make(ENV_NAME)
    env.action_space.seed(args.seed)
    writer = SummaryWriter(str(ROOT / "runs" / run_name))
    recent_rewards = deque(maxlen=20)
    episode_reward = 0.0
    best = BestCheckpoint(agent, score_fn)
    state, _ = env.reset(seed=args.seed)
    try:
        with tqdm(range(1, args.steps + 1), desc="Training", unit="step",
                  mininterval=0.5) as progress:
            for step in progress:
                random_phase = step <= args.warmup
                action = env.action_space.sample() if random_phase else agent.take_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                # Only true termination stops bootstrapping; a time limit does not.
                agent.store_transition(state, action, reward, next_state, terminated)
                state = next_state
                episode_reward += float(reward)

                if not random_phase:
                    metrics = agent.update()
                    if step % 100 == 0:
                        for name, value in metrics.items():
                            writer.add_scalar(name, value.item(), step)

                if terminated or truncated:
                    recent_rewards.append(episode_reward)
                    writer.add_scalar("Train/Reward", episode_reward, step)
                    episode_reward = 0.0
                    state, _ = env.reset()

                if step % args.eval_every == 0 or step == args.steps:
                    writer.add_scalar("Eval/Reward", best.update(), step)
                    average = np.mean(recent_rewards) if recent_rewards else float("nan")
                    progress.set_postfix(Avg20=f"{average:.1f}", Best=f"{best.score:.1f}",
                                         refresh=False)
    finally:
        env.close()
        writer.close()

    best.restore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=positive_int, default=20_000, help="environment steps")
    parser.add_argument("--warmup", type=positive_int, default=1000, help="random initial steps")
    parser.add_argument("--eval-every", type=positive_int, default=2000)
    add_common_args(parser)
    parser.add_argument("--model", help="test this saved model instead of training")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = gym.make(ENV_NAME)
    agent = SAC(env.observation_space.shape[0], env.action_space.shape[0],
                action_bound=float(env.action_space.high[0]))
    env.close()

    def policy(state):
        return agent.take_action(state, explore=False)

    def score():
        return evaluate(ENV_NAME, policy, args.val_episodes, seed=args.seed + 20_000, verbose=False)

    if args.model:
        agent.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    else:
        run_name = make_run_name("pendulum_sac")
        train(agent, args, run_name, score)
        save_model(agent.state_dict(), run_name)
    evaluate(ENV_NAME, policy, args.eval_episodes, args.render, seed=args.seed + 10_000)


if __name__ == "__main__":
    main()
