# rl-from-scratch

Classic reinforcement learning algorithms implemented from scratch in PyTorch, trained on small
[Gymnasium](https://gymnasium.farama.org/) environments. Each algorithm lives in one short file that
is meant to be read, and trains in about a minute or two on a CPU.

## Algorithms

| Algorithm | Implementation | Example | Environment |
|---|---|---|---|
| Q-learning | [q_learning.py](rl/q_learning.py) | [frozenlake_q_learning.py](examples/frozenlake_q_learning.py) | FrozenLake 8x8 |
| Dyna-Q | [dyna_q.py](rl/dyna_q.py) | [frozenlake_dyna_q.py](examples/frozenlake_dyna_q.py) | FrozenLake 8x8 |
| DQN (single network) | [dqn.py](rl/dqn.py) | [cartpole_dqn.py](examples/cartpole_dqn.py) | CartPole-v1 |
| Double DQN | [double_dqn.py](rl/double_dqn.py) | [cartpole_double_dqn.py](examples/cartpole_double_dqn.py) | CartPole-v1 |
| Dueling DQN | [dueling_dqn.py](rl/dueling_dqn.py) | [cartpole_dueling_dqn.py](examples/cartpole_dueling_dqn.py) | CartPole-v1 |
| REINFORCE | [reinforce.py](rl/reinforce.py) | [cartpole_reinforce.py](examples/cartpole_reinforce.py) | CartPole-v1 |
| A2C | [a2c.py](rl/a2c.py) | [cartpole_a2c.py](examples/cartpole_a2c.py) | CartPole-v1 |
| A3C | [a3c.py](rl/a3c.py) | [cartpole_a3c.py](examples/cartpole_a3c.py) | CartPole-v1 |
| TRPO (discrete) | [trpo.py](rl/trpo.py) | [cartpole_trpo.py](examples/cartpole_trpo.py) | CartPole-v1 |
| TRPO (continuous) | [trpo_continuous.py](rl/trpo_continuous.py) | [pendulum_trpo.py](examples/pendulum_trpo.py) | Pendulum-v1 |
| SAC | [sac.py](rl/sac.py) | [pendulum_sac.py](examples/pendulum_sac.py) | Pendulum-v1 |

DQN has its own hand-written prioritised replay buffer (uniform by default). Double and Dueling DQN
use TorchRL's prioritised buffer.

## Installation

```bash
conda create -n rl python=3.11
conda activate rl
pip install -r requirements.txt
```

## Usage

Train an agent, then test it:

```bash
python examples/cartpole_dqn.py
python examples/pendulum_trpo.py --num-envs 16
```

Add `--render` to watch the test episodes, and `--help` to list all options. The Pendulum examples can
also test a saved model without training:

```bash
python examples/pendulum_sac.py --model models/<file>.pt --render
```

Models are saved to `models/`. The policy-gradient examples other than A3C, and SAC, also log to
`runs/`:

```bash
tensorboard --logdir runs
```

Run the tests:

```bash
python -m pytest
```

## Results

Mean reward over 10 test episodes with the default settings, for three seeds:

| Algorithm | Environment | Seed 0 | Seed 1 | Seed 42 |
|---|---|---|---|---|
| Q-learning | FrozenLake 8x8 (max 1) | 1 | 1 | 1 |
| Dyna-Q | FrozenLake 8x8 (max 1) | 1 | 1 | 1 |
| DQN | CartPole-v1 (max 500) | 500 | 500 | 500 |
| Double DQN | CartPole-v1 (max 500) | 500 | 500 | 500 |
| Dueling DQN | CartPole-v1 (max 500) | 500 | 372 | 500 |
| REINFORCE | CartPole-v1 (max 500) | 500 | 500 | 500 |
| A2C | CartPole-v1 (max 500) | 500 | 496 | 498 |
| A3C | CartPole-v1 (max 500) | 500 | 497 | 500 |
| TRPO (discrete) | CartPole-v1 (max 500) | 500 | 493 | 500 |
| TRPO (continuous) | Pendulum-v1 (max 0) | -116 | -154 | -91 |
| SAC | Pendulum-v1 (max 0) | -108 | -131 | -85 |

FrozenLake is deterministic, so it is tested with a single episode. Training can collapse after
reaching a good policy, so the CartPole and Pendulum examples keep the parameters with the best
validation score; the test episodes use different seeds. Three seeds show that the code learns, not
how the algorithms rank. A3C is asynchronous and not exactly reproducible.

## Project layout

```
rl/           algorithms
examples/     training scripts
tests/        checks for targets, masking, sampling and the KL constraint
docs/         notes
playground/   small experiments
```

## Notes

- [TRPO: from discrete to continuous actions](docs/trpo.md)

## License

[MIT](LICENSE)
