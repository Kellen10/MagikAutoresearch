# MAGIk Autoresearch

This was me playing around with Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) on my own research. When he released it, he joked about how fun the early singularity turned out to be. I'm currently reading *The Singularity Is Near*, so I had to see it for myself.

The idea behind autoresearch: give an AI agent one file it's allowed to change, a benchmark it isn't allowed to touch, and a simple rule. Make an edit, run the benchmark, keep the edit if the score got better, throw it out if it didn't, and log the result. Then let it go.

I pointed it at [MAGIk](https://github.com/Kellen10/MAGIk), my genetic algorithm for switching off as many sensors as possible in a wireless sensor network while still keeping every point covered by at least *k* of them. This version uses the mobile variant, where each sensor is allowed to move a short distance first.

## What happened

The agent worked on the two medium scenarios: 300 sensors in a 100 × 100 field, with k = 2 and k = 3, and each sensor able to move up to 8 units. Every result in `results.tsv` stayed feasible, meaning full k-coverage, a connected network, and no sensor moved past its limit.

- **It dropped the genetic algorithm almost right away.** The first thing it kept was a greedy approach: start with everything on and turn sensors off one at a time as long as coverage holds.
- **Then it added swaps.** It turns one sensor back on if that lets several others turn off, and it tuned how many candidates to try.
- **It landed at about 70 active sensors on average,** down from 71.5 for plain greedy.
- **Then it went after speed.** A full benchmark went from 86 seconds to 4.3 seconds at the same score.

A note on the numbers: the first row in the log (150.5) is a 5-generation smoke test of the original GA, not a full run, so it isn't a baseline to compare against. This was a weekend experiment on the mobile variant, not a rematch with the published MAGIk; those results are in the paper. What I wanted to see was where an agent would take the problem when left alone, and it went somewhere I hadn't: fast greedy heuristics instead of evolution.

## Files

| File | What it is |
|---|---|
| `prepare.py` | The fixed benchmark: scenarios, sensor model, and the feasibility check. The agent wasn't allowed to edit it. |
| `MAGIk.py` | The solver, which is the file the agent rewrote. |
| `benchmark.py` | Runs the solver against the benchmark. |
| `program.md` | The instructions the agent followed. It still refers to `train.py`; the solver was later moved into `MAGIk.py`. |
| `results.tsv` | Every experiment the agent tried, whether it was kept or reverted, and why. |
| `MAGIk_graphs.py` | Plotting code carried over from the original repo. |

## Running it

```bash
pip install numpy
python benchmark.py --runs 1 --generations 5     # quick check
python benchmark.py --runs 5 --generations 250   # full benchmark
```

It prints whether every run was feasible and the average number of active sensors. Lower is better.

The original algorithm and paper (ICMU 2025) are in the [MAGIk repo](https://github.com/Kellen10/MAGIk).
