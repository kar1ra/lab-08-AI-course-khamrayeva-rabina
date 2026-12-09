"""Training, continuation, and policy evaluation."""

import hashlib
import math

import numpy as np

from lab08_core import (
    InventoryEnv, ShopParams, greedy_policy, run_value_iteration, score_policy,
)
from .checkpoint import CheckpointError, read_checkpoint, write_checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95


def _encode_q(q):
    return [[None if not np.isfinite(x) else float(x) for x in row] for row in q]


def _decode_q(raw, params):
    q = np.asarray([[(-np.inf if x is None else float(x)) for x in row] for row in raw],
                   dtype=np.float64)
    expected = (params.n_states, params.n_actions)
    if q.shape != expected:
        raise CheckpointError(f"Q table has shape {q.shape}, expected {expected}")
    mask = np.zeros(expected, dtype=bool)
    for stock in range(params.n_states):
        mask[stock, :params.capacity - stock + 1] = True
    if not np.isfinite(q[mask]).all() or not np.isneginf(q[~mask]).all():
        raise CheckpointError("Q table contains invalid legal or illegal action values")
    return q, mask


def _required(data, key):
    if key not in data:
        raise CheckpointError(f"checkpoint is missing {key}")
    return data[key]


def train(fee, days, seed, out, resume=None, alpha=None, half_life=None, epsilon=None):
    if fee < 0 or days < 1 or seed < 0:
        raise ValueError("fee and seed must be non-negative; days must be at least 1")

    if resume is None:
        alpha = 0.5 if alpha is None else alpha
        half_life = 50.0 if half_life is None else half_life
        epsilon = 0.2 if epsilon is None else epsilon
        params = ShopParams(order_fixed_cost=fee)
        mask = np.zeros((params.n_states, params.n_actions), dtype=bool)
        for stock in range(params.n_states):
            mask[stock, :params.capacity - stock + 1] = True
        q = np.zeros(mask.shape, dtype=np.float64)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.float64)
        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        env = InventoryEnv(params)
        state, _ = env.reset(seed=env_seed)
        agent_rng = np.random.default_rng(agent_seed)
        days_trained = 0
    else:
        data = read_checkpoint(resume)
        saved_fee = _required(data, "fee")
        saved_seed = _required(data, "seed")
        if fee != saved_fee or seed != saved_seed:
            raise CheckpointError("fee or seed does not match checkpoint")
        saved_alpha = float(_required(data, "alpha"))
        saved_half_life = float("inf") if data.get("half_life") == "inf" else float(_required(data, "half_life"))
        saved_epsilon = float(_required(data, "epsilon"))
        for supplied, saved, label in (
            (alpha, saved_alpha, "alpha"),
            (half_life, saved_half_life, "half-life"),
            (epsilon, saved_epsilon, "epsilon"),
        ):
            if supplied is not None and supplied != saved:
                raise CheckpointError(f"{label} does not match checkpoint")
        alpha, half_life, epsilon = saved_alpha, saved_half_life, saved_epsilon
        params = ShopParams(order_fixed_cost=fee)
        q, mask = _decode_q(_required(data, "q"), params)
        visits = np.asarray(_required(data, "visits"), dtype=np.float64)
        if visits.shape != mask.shape or not np.isfinite(visits).all() or (visits < 0).any():
            raise CheckpointError("visits table is invalid")
        env = InventoryEnv(params)
        env_state = _required(data, "environment")
        try:
            env.set_state(env_state)
            if env_state["stock"] is None or env_state["rng"] is None:
                raise ValueError("environment has not been initialized")
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"invalid environment state: {exc}") from exc
        state = int(env_state["stock"])
        agent_rng = np.random.default_rng()
        try:
            agent_rng.bit_generator.state = _required(data, "agent_rng")
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"invalid agent random state: {exc}") from exc
        days_trained = int(_required(data, "days_trained"))
        if days_trained < 0:
            raise CheckpointError("days_trained cannot be negative")

    if not (0 < alpha <= 1):
        raise ValueError("alpha must be in (0, 1]")
    if not (half_life > 0):
        raise ValueError("half-life must be positive")
    if not (0 <= epsilon <= 1):
        raise ValueError("epsilon must be in [0, 1]")

    for _ in range(days):
        action = epsilon_greedy(q, state, epsilon, mask, agent_rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_size = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step_size, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    payload = {
        "fee": int(fee),
        "seed": int(seed),
        "alpha": float(alpha),
        "half_life": "inf" if math.isinf(half_life) else float(half_life),
        "epsilon": float(epsilon),
        "days_trained": days_trained + days,
        "q": _encode_q(q),
        "visits": visits.tolist(),
        "environment": env.get_state(),
        "agent_rng": agent_rng.bit_generator.state,
    }
    write_checkpoint(out, payload)
    return payload


def evaluate(checkpoint_path):
    data = read_checkpoint(checkpoint_path)
    params = ShopParams(order_fixed_cost=int(_required(data, "fee")))
    q, mask = _decode_q(_required(data, "q"), params)
    policy = greedy_policy(q, mask, "trained policy")
    score = score_policy(params, policy, GAMMA)
    optimum_result = run_value_iteration(params, GAMMA, bellman_backup)
    orders = [int(np.argmax(policy.probs[s])) for s in range(params.n_states)]
    digest = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    return {
        "days_trained": int(_required(data, "days_trained")),
        "fee": int(_required(data, "fee")),
        "seed": int(_required(data, "seed")),
        "score": float(score),
        "optimum": float(optimum_result.score),
        "regret": float(optimum_result.score - score),
        "policy": orders,
        "q_sha256": digest,
    }
