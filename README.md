<img src="https://api.optimize.esa.int/media/images/3f127c7be4884d7a8869ba6e2f379d8b.full.jpeg" alt="Challenge 3: Programmable Cubes (ESA SpOC)"/>

# Programmable Cubes: Heuristic Optimisation

Solutions to the **Programmable Cubes** challenge of the ESA Space Optimisation Competition
(SpOC, GECCO 2024), built as a course project on the design and analysis of algorithms.
The project solves all three scenarios (ISS, JWST, Enterprise), compares three search
algorithms under identical conditions, and reaches scores well above the first working solutions.


## 1. The challenge

A reconfigurable structure is built from many identical cubes in 3D space. Cubes cannot fly: each
one can only **pivot** around its neighbours. The task is to turn an *initial* arrangement into a
*target* arrangement (a satellite-like shape) using as few commands as possible.

| Scenario | Cubes | Cube types | Command budget |
|---|---:|---:|---:|
| ISS | 148 | 3 | 6 000 |
| JWST | 643 | 6 | 30 000 |
| Enterprise | 1 472 | 10 | 100 000 |


### Rules of motion
![Pivoting Cubes](https://hcie.csail.mit.edu/research/Electrovoxel/images/ryo-concept-cam.png)

- A solution is a list of commands `[cube, command, cube, command, ..., -1]`. Six commands exist:
  `0`/`1` rotate counter-clockwise/clockwise around the z-axis, `2`/`3` around the x-axis and `4`/`5` around the y-axis.
- A command moves a cube by a pivot step (a unit step or a diagonal step, depending on the local
  neighbourhood). It is legal only if one of eight pivot patterns fits around the cube **and** the
  whole ensemble stays connected through faces when the cube is removed.
- An illegal command is ignored. The final position is whatever the simulator reaches.
- The same command on the same cube can move it differently depending on its neighbours, so commands
  are not fixed steps and the inverse command does not always undo a move.

### Objective
Cubes have types. A cube is *correct* if it ends on a target cell of its own type. With `C` correct
cubes out of `n`, `L` commands and budget `max_cmds`:

```
score = 0.9 * C / n + 0.1 * (1 - L / max_cmds)
f     = -(score - offset) / (1 - offset)          (lower f is better)
```

Correct cubes dominate the score. In ISS one extra correct cube is worth about 365 commands, so
the search must first place as many cubes as possible and then remove every unnecessary command.

## 2. Results

All values are verified with the official simulator (`programmable_cubes_UDP.fitness`).

| Scenario | f | Correct cubes C | Commands L | First working solution |
|---|---:|---:|---:|---:|
| ISS | **-0.96177** | 146 / 148 | 1 028 | -0.1327 (greedy) |
| JWST | **-0.75914** | 536 / 643 | 5 639 | -0.1224 (first annealing) |
| Enterprise | **-0.86923** | 1 347 / 1 472 | 14 405 | -0.0974 (first annealing) |

Best solutions are stored in `solutions/<problem>_pipeline_best.json` and the submission files in
`solutions/<problem>_pipeline_submission.json`.

## 3. Method

The work went through three stages. Each one fixed the main weakness of the previous.

1. **Greedy and Simulated Annealing.** Cubes of the same type are interchangeable, so the target
   cell of each misplaced cube is chosen by an optimal assignment (Hungarian algorithm) that is
   refreshed periodically. Annealing moves one cube at a time, scored by the L1 distance to its
   assigned cell.
2. **Pruning.** Annealing produces many wasted commands. A cube that leaves a position and later returns
   to it makes an *excursion*, and removing excursions is accepted only if every remaining command stays
   legal and `C` does not drop.
3. **Exact fast simulator and the full pipeline.** The official simulator scans every cube on every
   command, so it is too slow for millions of trials. `fastcubes.py` re-implements the same rules on a
   3D occupancy grid with numba (verified: zero mismatches against the official code) and is about 100
   times faster. On top of it:
   - the search *peeks* where a command would move a cube and decides before applying it, so rejected
     proposals cost no commands;
   - an exact **breadth-first repair** moves a wrong cube to the nearest free target cell of its type,
     solving cases where no single move reduces the distance;
   - pruning uses group testing: many excursions are removed together and the group is split on failure;
   - many seeds are run and only the best by `C` are pruned.

## 4. Algorithm comparison

Three search algorithms share the same simulator, proposals, objective, command budget and seeds.
They differ only in the acceptance rule:

| Algorithm | Acceptance rule |
|---|---|
| Simulated Annealing (SA) | Metropolis rule, temperature 0.5 to 0.25 |
| Tabu Search | Best of 16 candidates, forced move, tabu list for 100 iterations |
| Random Restart Local Search (RRLS) | Hill climbing, only non-worsening moves, many random restarts |

Every result is reported after three stages: raw search, plus BFS repair, plus pruning.

ISS, 12 seeds, mean f:

| Algorithm | Raw search | + repair | + pruning |
|---|---:|---:|---:|
| SA | -0.805 | -0.836 | -0.906 |
| Tabu Search | -0.871 | -0.877 | -0.913 |
| RRLS | -0.509 | -0.836 | -0.843 |

Findings:
- RRLS gets stuck early, since accepting only improving moves cannot leave local minima.
- Tabu Search is clearly ahead on the raw search. After repair and pruning, SA and Tabu are within the
  seed-to-seed variation (about 0.013).
- The repair and pruning stages matter as much as the search algorithm itself.

## 5. Repository structure

```
programmable_cubes_UDP.py   official problem definition and simulator
CubeMoveset.py              official move patterns
data/, problems/            scenarios (cube positions and types, budgets)

fastcubes.py                exact fast simulator (numba)
fast_sa.py                  simulated annealing on the fast simulator
fast_tabu.py                tabu search on the fast simulator
endgame.py                  exact BFS repair of single cubes
fast_prune.py               removal of redundant commands
pipeline.py                 many seeds, repair, prune, verify, save
fast_compare.py             fair comparison of SA, Tabu and RRLS
fast_tune.py                parameter grid search
multi_endgame.py            many seeds with repair
analyze_sol.py              inspect the wrong cubes of a solution
compare.py                  tables and charts of older runs

annealing_v5.py             shared helpers (matching, official check, saving)
tabu_search_v2.py           earlier tabu implementation
archive/                    earlier versions of the code
solutions/                  best solutions and submission files
results/                    experiment tables and charts
```

## 6. How to run

```bash
pip install -r requirements.txt

python fastcubes.py ISS 20000                  # simulator self-test, expect "mismatches: 0"
python pipeline.py ISS --seeds 500 --top 10    # search, repair, prune, verify, save the best
python fast_compare.py ISS --seeds 12          # compare SA, Tabu Search and RRLS
```

`pipeline.py` saves `solutions/<problem>_pipeline_best.json` only if the result is better than the
stored one, and every pruned candidate goes to `solutions/candidates/`. Use `--workers` to set the
number of processes. Enterprise pruning takes about 10 minutes per solution.

## 7. Reproducing and verifying a solution

```python
import json
import numpy as np
from programmable_cubes_UDP import programmable_cubes_UDP

udp = programmable_cubes_UDP("ISS")
chromosome = np.array(json.load(open("solutions/iss_pipeline_best.json"))["chromosome"])
print(udp.fitness(chromosome))      # [-0.96177...]
```
