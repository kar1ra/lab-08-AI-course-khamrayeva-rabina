"""The three learning functions used by the Lab 08 harness."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Compute one Bellman lookahead for every legal state-action pair."""
    q = reward + gamma * np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Choose a legal greedy action, or explore uniformly among legal actions."""
    legal = np.flatnonzero(mask[state])
    if legal.size == 0:
        raise ValueError(f"state {state} has no legal actions")
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    legal_values = q[state, legal]
    return int(legal[int(np.argmax(legal_values))])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Apply the one-step Q-learning update in place."""
    next_best = float(np.max(q[next_state, mask[next_state]]))
    target = reward + gamma * next_best
    q[state, action] += alpha * (target - q[state, action])
