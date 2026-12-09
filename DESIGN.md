# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table | Saved | Contains the learned action values. |
| Visit counts | Saved | Determines the next learning rate for each state-action pair. |
| Shop stock, day and demand RNG state | Saved | Training must continue with the same demand stream and episode position. |
| Agent RNG state | Saved | Exploration must continue with the same random stream. |
| Fee, seed and learning settings | Saved | Required to validate a resume and reproduce the run. |
| Total trained days | Saved | Evaluation reports the total across sessions. |
| Legality mask | Recomputed | It is determined by the fixed shop capacity. |
| Transition and reward tables | Recomputed | They are deterministic functions of the shop parameters. |
| Greedy policy and scores | Recomputed | They are derived from the Q table and shop model. |

The program does not replay previous days because replay would take time proportional to all earlier training and would still require reproducing every earlier action and random draw. Saving the Q table alone is insufficient: visit counts affect the learning-rate schedule, while both random-generator states determine future exploration and demand. Replaying would also make continuation slower as the checkpoint grows older.

## 2. Tools and storage

- **Checkpoint format:** JSON. A binary NumPy archive was considered, but JSON is inspectable and stores the shop and generator states alongside the arrays. The Q table's illegal actions are encoded as `null` and restored as negative infinity.
- **Command line library:** `argparse`. A third-party CLI package was considered, but the standard library is sufficient for this small command interface and adds no dependency.
- **Test tool:** `pytest`. The standard `unittest` library was considered; pytest makes the tests concise and works with the supplied assertion-based checks.
- **Dependency pinning:** exact versions in `requirements.txt`. A lockfile workflow was considered; pip requirements are straightforward to install in a fresh virtual environment.
- **CI:** GitHub Actions. Local-only testing was considered, but CI runs the test suite automatically on pushes and pull requests.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing checkpoint | Prints a short error to standard error and exits unsuccessfully. | `test_bad_checkpoint_has_no_traceback` |
| Unsupported or damaged checkpoint | Rejects the checkpoint with a short error. | Checkpoint validation is exercised by the checkpoint reader and CLI tests. |
| Invalid command-line value | `argparse` rejects it before training starts. | CLI validation is enforced by argument types. |
| Resume settings do not match | Rejects the resume before writing the output checkpoint. | `test_resume_rejects_changed_fee` |
| Split training differs from one run | The exact-state comparison test fails. | `test_split_training_matches_one_session` |

One failure not handled is recovery from a machine losing power while the operating system is replacing the checkpoint. Atomic replacement protects against a partially written destination file, but a robust backup-and-recovery scheme would require retaining previous checkpoint versions and validating them on startup.

## 4. AI-use declaration

ChatGPT was used to help design and draft the package structure, learner functions, checkpoint handling, command-line interface, tests, CI workflow, and documentation. The supplied `lab08_core.py` was not authored or modified by ChatGPT. The student must review, run, understand, and take responsibility for every submitted part.
