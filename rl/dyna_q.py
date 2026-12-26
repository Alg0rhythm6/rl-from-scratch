"""Tabular Dyna-Q: Q-learning plus planning with a learned (memorised) model."""

import random

from rl.q_learning import QLearning


class DynaQ(QLearning):
    """Assumes a deterministic environment: the model keeps one outcome per (state, action)."""

    def __init__(self, state_size, action_size, alpha=0.1, gamma=0.99, epsilon=0.1,
                 planning_steps=10, seed=None):
        super().__init__(state_size, action_size, alpha, gamma, epsilon)
        self.planning_steps = planning_steps
        self.model = {}        # (state, action) -> (reward, next_state, terminated)
        self.visited = []      # keys of the model, so sampling is O(1)
        self.rng = random.Random(seed)

    def learn(self, state, action, reward, next_state, terminated):
        self.update_q(state, action, reward, next_state, terminated)
        if (state, action) not in self.model:
            self.visited.append((state, action))
        self.model[(state, action)] = (reward, next_state, terminated)
        self.plan()

    def plan(self):
        """Replay `planning_steps` remembered transitions through the Q-learning update."""
        for _ in range(self.planning_steps):
            state, action = self.rng.choice(self.visited)
            self.update_q(state, action, *self.model[(state, action)])
