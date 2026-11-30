# MAGIk Autoresearch

In March, Andrej Karpathy put out [autoresearch](https://github.com/karpathy/autoresearch) as a weekend project and then [followed it up](https://x.com/karpathy) with:

> Who knew early singularity could be this fun? :)

As an avid singularity discusser, I had to check it out myself, so I ran it on a research project I already had going: adding mobility to MAGIk.

The setup is simple. The agent gets one file it can change and a benchmark it can't. It makes a change, runs the benchmark, keeps the change if the score got better, and tosses it if not. Then you walk away and let it go.

Quick background: [MAGIk](https://github.com/Kellen10/MAGIk) is my genetic algorithm for switching off as many sensors as possible in a wireless sensor network while every point stays covered by at least *k* of them. The mobile version lets each sensor move a short distance first.

## What happened

The agent worked on the two medium scenarios: 300 sensors in a 100 × 100 field, with k = 2 and k = 3, and each sensor able to move up to 8 units. Every result in `results.tsv` stayed feasible, meaning full k-coverage, a connected network, and no sensor moved past its limit.

- **It dropped the genetic algorithm almost right away.** The first thing it kept was a greedy approach: start with everything on and turn sensors off one at a time as long as coverage holds.
- **Then it added swaps.** It turns one sensor back on if that lets several others turn off, and it tuned how many candidates to try.
- **It landed at about 70 active sensors on average,** down from 71.5 for plain greedy.
- **Then it went after speed.** A full benchmark went from 86 seconds to 4.3 seconds at the same score.

Quick note on that 150.5 in the first row of the log: that's just a 5-generation smoke test of the original GA, not a real baseline. This was me messing around on the mobile variant, not a rematch with the published MAGIk (that's what the paper is for). Mostly I wanted to see where an agent would take the problem on its own, and it went somewhere I didn't expect: greedy heuristics instead of evolution.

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
