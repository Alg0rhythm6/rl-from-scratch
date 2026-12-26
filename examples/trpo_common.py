# Author: Alg0rhythm6
# Date: 2026-12-26 00:24:24
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/trpo_common.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Training loop shared by the discrete and continuous TRPO examples."""

from collections import deque

import gymnasium as gym
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from common import ROOT, BestCheckpoint, positive_int


def add_trpo_args(parser, iterations):
    parser.add_argument("--iterations", type=positive_int, default=iterations, help="policy updates")
    parser.add_argument("--steps", type=positive_int, default=2048,
                        help="environment steps per update, split over the environments")
    parser.add_argument("--num-envs", type=positive_int, default=8)
    parser.add_argument("--async-envs", action="store_true",
                        help="run each environment in its own process")
    parser.add_argument("--eval-every", type=positive_int, default=10)


def train_trpo(agent, env_name, args, run_name, score_fn, to_env_action=lambda action: action,
               scale_reward=lambda reward: reward, target=float("inf"), stop_passes=3):
    """
    Collect a batch from all environments, update, and evaluate every `eval_every` updates.

    `score_fn()` returns the current greedy score. The best parameters seen are restored at the
    end. Training stops early after `stop_passes` consecutive scores of at least `target`.
    """
    # SAME_STEP: a finished environment resets immediately, so next_states already holds the first
    # state of the new episode. The real last state is in infos["final_obs"].
    envs = gym.make_vec(
        env_name,
        num_envs=args.num_envs,
        vectorization_mode="async" if args.async_envs else "sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    writer = SummaryWriter(str(ROOT / "runs" / run_name))
    rollout_steps = max(1, args.steps // args.num_envs)
    recent_rewards = deque(maxlen=100)
    episode, episode_rewards = 0, np.zeros(args.num_envs)
    best, passes = BestCheckpoint(agent, score_fn), 0
    states, _ = envs.reset(seed=args.seed)

    try:
        with tqdm(range(1, args.iterations + 1), desc="Training", unit="it",
                  mininterval=0.5) as progress:
            for iteration in progress:
                for _ in range(rollout_steps):
                    actions = agent.take_action(states)
                    next_states, rewards, terminated, truncated, infos = envs.step(
                        to_env_action(actions))
                    episode_ends = terminated | truncated
                    episode_rewards += rewards

                    real_next_states = next_states.copy()
                    for i in np.flatnonzero(episode_ends):
                        real_next_states[i] = infos["final_obs"][i]
                        episode += 1
                        recent_rewards.append(episode_rewards[i])
                        writer.add_scalar("Train/Reward", episode_rewards[i], episode)
                        episode_rewards[i] = 0.0

                    agent.store_transition(states, actions, scale_reward(rewards),
                                           real_next_states, terminated, episode_ends)
                    states = next_states

                improvement, critic_loss = agent.update()
                writer.add_scalar("Train/SurrogateImprovement", improvement, iteration)
                writer.add_scalar("Loss/Critic", critic_loss, iteration)

                if iteration % args.eval_every == 0 or iteration == args.iterations:
                    score = best.update()
                    writer.add_scalar("Eval/Reward", score, iteration)
                    passes = passes + 1 if score >= target else 0
                average = np.mean(recent_rewards) if recent_rewards else float("nan")
                progress.set_postfix(Avg100=f"{average:.1f}", Best=f"{best.score:.1f}",
                                     refresh=False)
                if passes >= stop_passes:
                    break
    finally:
        envs.close()
        writer.close()

    best.restore()
