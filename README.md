# Lab 08 — Shoplearn

A command-line Q-learning program for the supplied inventory shop. It supports resumable training, policy evaluation, and comparison of the three Lab 07 routes.

## Requirements

- Python 3.12
- Git

## Setup

```bash
git clone https://github.com/kar1ra/lab-08-AI-course-khamrayeva-rabina.git
cd lab-08-AI-course-khamrayeva-rabina
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 7 --out checkpoint.json
```

Continue for another session without replaying previous days:

```bash
python -m shoplearn train --fee 200 --days 2000 --seed 7 --resume checkpoint.json --out checkpoint.json
```

Optional settings are `--alpha`, `--half-life` and `--epsilon`. On resume, omitted settings are loaded from the checkpoint; supplied settings must match. Use `inf` for a constant step size.

## Evaluate

```bash
python -m shoplearn evaluate checkpoint.json
```

The command prints one JSON object containing the trained policy, its exact score, the value-iteration optimum, regret, and a SHA-256 digest of the Q table.

## Compare

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Tests

```bash
python -m pytest
```

The tests include the supplied learner checks, command-line checks, and a split-session test that compares the saved training state against one uninterrupted run.

## Checkpoint

The versioned JSON checkpoint stores the Q table, visit counts, shop state and demand-generator state, agent-generator state, training settings, and total number of trained days. Illegal actions in the Q table are represented as JSON `null` and restored as negative infinity. Checkpoint writes use a temporary file and atomic replacement.

## Design

See [DESIGN.md](DESIGN.md) for storage decisions, tools, failure behaviour, and the AI-use declaration.
