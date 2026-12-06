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

All values are verified with the official simulator (programmable_cubes_UDP.fitness). Exact C and L values are in results/comparison_final.csv.

| Scenario | Algorithm | f | Correct cubes C | Commands L |
|---|---|---:|---:|---:|
| ISS | Simulated Annealing | -0.96925 | 147 / 148 | 1 049 |
| ISS | Evolution Strategy | **-0.98782** | 148 / 148 | 560 |
| JWST | Simulated Annealing | -0.76683 | 540 / 643 | 5 704 |
| JWST | Evolution Strategy | **-0.94381** | 623 / 643 | 3 400 |
| Enterprise | Simulated Annealing | -0.86923 | 1 347 / 1 472 | 14 405 |
| Enterprise | Evolution Strategy | **-0.95441** | 1 433 / 1 472 | 7 818 |


![Comparison of the two algorithms](results/compare_final.png)

Best solutions are stored in solutions/.

## 3. Common building blocks
 
Both algorithms share the same components.
 
- **Exact fast simulator** (`fastcubes.py`). The official simulator scans every cube on every command,
  which is too slow for millions of trials. The fast version re-implements the same rules on a 3D
  occupancy grid with numba (verified: zero mismatches against the official code) and is about 100
  times faster.
- **Exact BFS repair** (`endgame.py`). A breadth-first search moves a wrong cube to the nearest free
  target cell of its type, solving cases where no single move improves the solution. A
  *kick-and-repair* step moves helper cubes out of the way and repairs again.
- **Pruning** (`fast_prune.py`). When a cube leaves a position and later returns to it, the commands in
  between are an *excursion*. Many excursions are removed together (group testing) and the group is
  split on failure. A removal is accepted only if every remaining command stays legal and `C` does not drop.
- **Official verification**. Every result is re-checked with the official simulator before it is saved,
  and a stored solution is replaced only by a better one.
 
## 4. Algorithm 1: Simulated Annealing pipeline
 
`fast_sa.py`, `pipeline.py`
 
1. Cubes of the same type are interchangeable, so each misplaced cube is matched to a target cell by an
   optimal assignment (Hungarian algorithm), refreshed periodically.
2. Annealing proposes one command at a time and *peeks* where the command would move the cube, so rejected
   proposals cost no commands. Acceptance follows the Metropolis rule, temperature 0.5 to 0.25, scored by
   the L1 distance to the assigned cell.
3. Many seeds are run, the best by `C` get BFS repair and pruning, and the best result is verified and saved.
 
Weakness: a random search can freeze cubes in place, leave wrong-type cubes sitting on other types'
target cells, and leave free target cells enclosed in pockets that are never reachable.
 
## 5. Algorithm 2: Evolution Strategy over a constructive builder
 
`construct.py`, `evolve.py`
 
**Decoder (constructive builder).** Instead of moving cubes at random, the builder places them one at a
time. For a wrong cube it runs a BFS over positions with all other cubes fixed, which gives every
reachable free target cell of its type together with the shortest path. Each candidate is scored by
 
```
path length + w * occupied_neighbours(target cell) + noise + priority[target cell]
```
 
With a negative weight `w`, target cells that are almost walled in by other cubes are filled first,
before they become unreachable. A final kick-and-repair and pruning pass finishes the solution.
 
**Search (Evolution Strategy).** The genome is one priority value per target cell (random keys). It is
decoded by the builder, and the fitness is `C` first and a shorter `L` second. A (1 + lambda) strategy
mutates a fraction of the priorities each generation and keeps the best child. With `--noise 0` and a
fixed seed the whole run is deterministic and reproducible.
 
This removes the main weaknesses of Algorithm 1, because the ordering of the placements is searched
directly instead of being left to chance.
 
## 6. Repository structure
 
```
programmable_cubes_UDP.py   official problem definition and simulator
CubeMoveset.py              official move patterns
data/, problems/            scenarios (cube positions and types, budgets)
 
fastcubes.py                exact fast simulator (numba)
fast_sa.py                  simulated annealing on the fast simulator
endgame.py                  exact BFS repair and kick-and-repair
fast_prune.py               removal of redundant commands
pipeline.py                 Algorithm 1: many seeds, repair, prune, verify, save
construct.py                constructive builder
evolve.py                   Algorithm 2: Evolution Strategy over the builder
compare_final.py            comparison of the two algorithms
annealing_v5.py             shared helpers (matching, official check, saving)
 
solutions/                  best solutions and submission files
results/                    comparison table and chart
```
 
## 7. How to run
 
```bash
pip install -r requirements.txt
 
python fastcubes.py ISS 20000                  # simulator self-test, expect "mismatches: 0"
 
# Algorithm 1
python pipeline.py ISS --seeds 500 --top 10
 
# Algorithm 2
python evolve.py ISS --generations 40 --lam 8 --workers 4 --mutate 0.1 --amp 6 \
                 --walled -8 --noise 0 --seed 0
 
python compare_final.py                        # table and chart of both algorithms
```
 
Both algorithms save `solutions/<problem>_..._best.json` only if the result is better than the stored
one. Use `--workers` to set the number of processes. Enterprise runs take several hours.
```
