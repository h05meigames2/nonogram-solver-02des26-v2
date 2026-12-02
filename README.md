[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/h05meigames2/nonogram-solver-02des26-v2/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/h05meigames2/nonogram-solver-02des26-v2/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

# Nonogram solver — make.fun bounty

Entry for [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) on make.fun ($150 USDC). One program, `main.ts`, answers all 10 puzzles of a set in a single run: Node 22, no dependencies, no network, no clock, fully deterministic (two runs write byte-identical output).

## How it works

1. **Exact line solving.** Each row/column is solved by a forward/backward reachability DP over the block-placement automaton: every cell that can only be filled, or only be empty, in some consistent placement is forced.
2. **Propagation + probing + backtracking.** Forced cells propagate on a worklist; then probing tries every undecided cell both ways (each trial propagated from that cell's row and column only) and keeps every deduction both trials agree on. On dense random instances probing leaves only dozens of unknowns, and backtracking — branching on the whole line with the fewest consistent placements — finishes in milliseconds.
3. **Deterministic Gibbs row resampling.** For the largest instances probing leaves thousands of cells undecided, so the solver resamples whole rows from the Boltzmann distribution over valid placements, weighted by a cheap proxy of the columns' joint violation (a run-alignment cost that is 0 exactly when a line satisfies its clue). Whole-row moves cross the barriers single-cell flips cannot. All budgets are counts of work, never the clock.

## Practice set results

| | |
|---|---|
| Solved | 6 / 10 puzzles (i001–i006) |
| Score | 6,000 / 10,000 points (checker) |
| House baseline (line-guess 1.0.0) | 2 / 10 puzzles, 2,000 points |
| Total wall time | ~19 s locally for the whole set (limit 60 s) |
| Determinism | two runs, byte-identical output |
| `grade-local` (kit CLI, process driver) | valid, score 600,000 / 1,000,000, answered 10/10, passed, both executions ~19 s, L1 reproduced |

The four unsolved practice puzzles (i007–i010, 60–70 a side) resist probing and exact search — the kit's own reference search with probing also fails on them — and the stochastic layer only narrows their violation, so they are answered best-effort in the correct format.

## Run it

```sh
MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=path/to/out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`), writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`) — one line per row, `#` filled, `.` empty — for every puzzle, even one it cannot solve.

Built from scratch for this bounty. MIT licensed.
