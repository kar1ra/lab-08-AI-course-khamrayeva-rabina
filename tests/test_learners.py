import numpy as np

from lab08_core import check_bellman_backup, check_q_learning
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_bellman_backup_contract():
    check_bellman_backup(bellman_backup)


def test_q_learning_contract():
    check_q_learning(epsilon_greedy, q_update)


def test_epsilon_zero_uses_smallest_tied_legal_action():
    mask = np.array([[True, True, True]])
    q = np.array([[4.0, 4.0, 1.0]])
    assert epsilon_greedy(q, 0, 0.0, mask, np.random.default_rng(1)) == 0
