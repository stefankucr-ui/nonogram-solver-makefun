# Nonogram solver — make.fun entry

Solves the 10-puzzle sets of the make.fun bounty "Build the best nonogram
solver" (nonogram-solver-01-run-20261202). Pure Node 22, no dependencies,
no network, no clock reads: every limit is counted in work units, so two
executions write the same bytes.

## Run

```sh
MAKEFUN_INPUT_DIR=<input dir> MAKEFUN_OUTPUT_DIR=<output dir> node main.ts
```

Reads `<input>/<id>/puzzle.txt` for every `<id>` and writes
`<output>/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Method

Three layers, cheapest first, per puzzle (smallest puzzles first):

1. **Exact.** DP line solving (forward/backward placement DP) to a fixed
   point, full probing (each unknown cell tried both ways), then depth-first
   search branching over the consistent placements of the most constrained
   line. Solves the small and medium puzzles outright.
2. **Belief propagation.** Min-sum message passing between row and column
   factors; each factor's messages are forward/backward DP min-marginals.
   A small seeded random field breaks symmetry; the most confident cells
   are decimated in batches. The decoded grid is checked after every round
   and decimation stops early once it is close (≤ 8 violated lines).
3. **Residual exact search.** From a close decode, unfix the cells of the
   violated lines plus the least-confident cells and finish with the exact
   DFS. A full grid is only accepted after every row and column clue is
   verified (a line that becomes full through another line's solve is
   re-checked, not assumed).

Budgets are work-counted, never clock-counted: at most 150k line solves of
exact search per small puzzle, 600 BP iterations per seed (seeds 1–4),
50k line solves per residual attempt, 2,500 BP iterations and 600k line
solves for the whole set. If a puzzle is still unsolved, an all-empty grid
is written so every instance is always answered in the stated format.

## Practice-set result

10/10 solved, score **1,000,000**, `passed: 1`, in ~15 s on one core
(house baseline line-guess 1.0.0 scores 200,000 on the same set).
Verified with the kit's own scorer and with
`grade-local --driver process` (score 1,000,000, `prize_eligible: true`),
and two consecutive runs produce byte-identical outputs.
