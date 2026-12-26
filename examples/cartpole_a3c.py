# Author: Alg0rhythm6
# Date: 2026-11-01 16:54:52
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/examples/cartpole_a3c.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Train and test A3C on CartPole-v1 with several CPU worker processes."""

import argparse

from common import (
    BestCheckpoint,
    add_common_args,
    evaluate,
    make_run_name,
    positive_int,
    save_model,
)
from rl.a3c import train

ENV_NAME = "CartPole-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=positive_int, default=4000,
                        help="total episodes over all workers")
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--rollout-steps", type=positive_int, default=20,
                        help="maximum steps between updates")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    add_common_args(parser)
    args = parser.parse_args()

    # Workers update asynchronously, so a fixed seed does not make runs fully reproducible.
    best = None

    def validate(model):
        nonlocal best
        if best is None:
            best = BestCheckpoint(model, lambda: evaluate(
                ENV_NAME, lambda state: model.take_action(state, explore=False),
                args.val_episodes, seed=args.seed + 20_000, verbose=False))
        best.update()

    model = train(args.episodes, args.workers, args.rollout_steps, args.lr, args.gamma,
                  seed=args.seed, env_id=ENV_NAME, on_log=validate)
    best.agent = model
    best.restore()
    save_model(model.state_dict(), make_run_name("cartpole_a3c"))
    evaluate(ENV_NAME, lambda state: model.take_action(state, explore=False),
             args.eval_episodes, args.render, seed=args.seed + 10_000)


if __name__ == "__main__":
    main()
