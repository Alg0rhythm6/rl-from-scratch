# TRPO: from discrete to continuous actions

Code: [rl/trpo.py](../rl/trpo.py) (discrete), [rl/trpo_continuous.py](../rl/trpo_continuous.py)
(continuous). Each file contains the whole algorithm and can be read on its own.

## One update

TRPO maximises a surrogate objective while limiting how far the policy moves:

$$
\max_\theta \; \mathbb{E}\left[\frac{\pi_\theta(a|s)}{\pi_{\text{old}}(a|s)} A(s,a)\right]
\quad \text{s.t.} \quad \mathbb{E}\left[D_{KL}(\pi_{\text{old}} \,\|\, \pi_\theta)\right] \le \delta
$$

`update()` does the following:

1. Compute TD errors with the critic as it was during sampling, then GAE advantages, and normalise them.
2. Update the critic.
3. Record the old policy's distribution and log-probabilities.
4. Compute the surrogate gradient $g$ and solve $Hx = g$ with conjugate gradient, where $H$ is the
   Hessian of the KL divergence. Only Hessian-vector products are needed, never $H$ itself.
5. Scale the step to the largest size the constraint allows, $\sqrt{2\delta / (x^T H x)}$, then shrink
   it with a line search until the objective improves and the KL constraint holds.
6. Clear the trajectory. TRPO is on-policy, so old data cannot be reused.

## Discrete or continuous

Only the action distribution changes:

| | Discrete | Continuous |
|---|---|---|
| Network output | one logit per action | mean and standard deviation |
| Distribution | `Categorical` | `Independent(Normal, 1)` |
| Action | integer | float vector |
| Greedy action | most likely action | mean |

The two files therefore differ only in the policy network and the dtype of the stored actions. The
rest is repeated on purpose, so that neither file depends on the other.

## Vectorised environments

Every step stores a batch from N environments, so the data has shape `(T, N, ...)`. The agent never
needs to be told N. Only GAE has to keep the environments apart, with one accumulator for each:

```python
running = torch.zeros_like(deltas[0])       # (N,)
for t in reversed(range(len(deltas))):
    running = deltas[t] + gamma * lmbda * running * (1 - episode_ends[t])
    advantages[t] = running
```

## Common mistakes

- **Mixing up `terminated` and `episode_end`.** `terminated` masks the bootstrap value V(s').
  `episode_end` (`terminated or truncated`) only stops GAE from crossing episodes. Pendulum never
  terminates, it only times out, so its bootstrap value must always be kept.
- **Storing clipped actions.** Clip only for `env.step()`. Otherwise the stored action does not match
  the log-probability it was sampled with.
- **Using the state after an automatic reset.** With `AutoresetMode.SAME_STEP`, a finished environment
  returns the first state of its next episode. The real last state is in `infos["final_obs"]`.
- **Forgetting to sum over action dimensions.** Without the sum (done here by `Independent`),
  `log_prob` has shape `(T, N, action_dim)` and can broadcast against the advantages without an error.
- **Leaving unused layers in the network.** `torch.autograd.grad` raises an error for parameters that
  do not contribute to the output.
