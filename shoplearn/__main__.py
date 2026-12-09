"""Command-line interface: python -m shoplearn."""

import argparse
import json
import math
import sys

from lab08_core import ShopParams, compare_strategies
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import evaluate, train


def non_negative_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def positive_int(value):
    number = non_negative_int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def positive_float(value):
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return number


def half_life_value(value):
    if value.lower() == "inf":
        return float("inf")
    return positive_float(value)


def alpha_value(value):
    number = positive_float(value)
    if number > 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return number


def epsilon_value(value):
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be in [0, 1]")
    return number


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m shoplearn")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--fee", type=non_negative_int, required=True)
    p_train.add_argument("--days", type=positive_int, required=True)
    p_train.add_argument("--seed", type=non_negative_int, required=True)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--resume")
    p_train.add_argument("--alpha", type=alpha_value)
    p_train.add_argument("--half-life", type=half_life_value)
    p_train.add_argument("--epsilon", type=epsilon_value)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("file")

    p_compare = sub.add_parser("compare")
    p_compare.add_argument("--fee", type=non_negative_int, required=True)
    p_compare.add_argument("--days", type=positive_int, required=True)
    p_compare.add_argument("--n-seeds", type=positive_int, required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            train(args.fee, args.days, args.seed, args.out, args.resume,
                  args.alpha, args.half_life, args.epsilon)
        elif args.command == "evaluate":
            print(json.dumps(evaluate(args.file), separators=(",", ":"), allow_nan=False))
        else:
            if args.n_seeds < 2:
                raise ValueError("--n-seeds must be at least 2")
            params = ShopParams(order_fixed_cost=args.fee)
            comparison = compare_strategies(
                params, 0.95, backup=bellman_backup,
                choose_action=epsilon_greedy, update=q_update,
                q_steps=args.days, seeds=tuple(range(args.n_seeds)),
            )
            rows = [
                {key: row[key] for key in ("route", "runs", "regret_mean", "score_sd")}
                for row in comparison.rows()
            ]
            result = {
                "fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                "optimum": comparison.optimum, "routes": rows,
            }
            print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
