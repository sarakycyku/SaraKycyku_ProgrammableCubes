"""evolve.py: (1+lambda) evolution strategy over per-cell build priorities (a random-key genome).

Genome = one priority number per target cell. The decoder (construct.Constructor) builds the shape with exact BFS
routing; a cell with a lower priority number is filled earlier. Fitness = number of correct cubes C (then shorter L).
Mutation re-draws the priorities of a random subset of cells; the offspring replaces the parent if it is not worse.
Usage: python evolve.py ISS --generations 20 --lam 4 --workers 2 --mutate 0.05 --amp 6
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
from fast_sa import Context
from construct import Constructor
from annealing_v5 import official_result

_ctx = None
_P = {}


def init(problem, params):
    global _ctx, _P
    _ctx = Context(problem)
    _P = params


def evaluate(job):
    seed, genome = job
    eg = Constructor(_ctx, seed=seed, walled=_P["walled"], noise=_P["noise"], prio=genome)
    c = eg.build()
    if _P["kicks"]:
        eg.kick_and_repair(_P["kicks"], depth=2, radius=3, verbose=False, time_limit=_P["kick_seconds"])
        c = eg.correct()
    return seed, c, eg.moves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem")
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--lam", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mutate", type=float, default=0.05, help="fraction of cells re-drawn per offspring")
    ap.add_argument("--amp", type=float, default=6.0, help="priority range (same units as path length)")
    ap.add_argument("--walled", type=float, default=-8.0)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--kicks", type=int, default=0)
    ap.add_argument("--kick-seconds", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final-kicks", type=int, default=0, help="kick-and-repair iterations on the best solution at the end")
    ap.add_argument("--final-kick-seconds", type=float, default=600)
    ap.add_argument("--prune-minutes", type=float, default=5)
    a = ap.parse_args()
    params = dict(walled=a.walled, noise=a.noise, kicks=a.kicks, kick_seconds=a.kick_seconds)
    rng = np.random.default_rng(a.seed)
    ctx = Context(a.problem)
    size = ctx.tgt_type_grid.size
    cells = np.flatnonzero((ctx.tgt_type_grid >= 0).ravel())
    parent = np.zeros(size)
    t0 = time.time()
    best_c, best_moves, history = -1, None, []
    with Pool(a.workers, initializer=init, initargs=(a.problem, params)) as pool:
        for gen in range(a.generations + 1):
            kids = []
            for _ in range(a.lam):
                g = parent.copy()
                if gen > 0:
                    pick = rng.choice(cells, max(1, int(a.mutate * len(cells))), replace=False)
                    g[pick] = rng.random(len(pick)) * a.amp
                kids.append(g)
            res = pool.map(evaluate, [(a.seed, g) for g in kids], chunksize=1)
            for g, (seed, c, moves) in zip(kids, res):
                if c > best_c or (c == best_c and len(moves) < len(best_moves)):
                    best_c, best_moves, parent = c, moves, g
            history.append(best_c)
            print(f"gen {gen:3d} | offspring C {[r[1] for r in res]} | best C {best_c} | {time.time() - t0:.0f}s", flush=True)
    if a.final_kicks:
        from endgame import Endgame
        eg = Endgame(ctx, best_moves, seed=a.seed)
        eg.repair()
        eg.kick_and_repair(a.final_kicks, depth=2, radius=3, verbose=False, time_limit=a.final_kick_seconds)
        best_moves = eg.moves
        print(f"after final kicks: C={eg.correct()} L={len(best_moves)}", flush=True)
    from fast_prune import Pruner
    best_moves = Pruner(ctx).prune(best_moves, time.time() + a.prune_minutes * 60, verbose=False)
    f, c = official_result(ctx.udp, best_moves, ctx.udp.initial_cube_types, ctx.target_positions,
                           ctx.udp.target_cube_types, ctx.num_types)
    print(f"BEST {a.problem}: f={f:.5f} C={c} L={len(best_moves)}")
    out = f"solutions/{a.problem.lower()}_evolve_best.json"
    old = json.load(open(out))["fitness"] if os.path.exists(out) else 1e9
    if f < old:
        json.dump({"problem": a.problem, "fitness": f, "C": int(c), "L": len(best_moves),
                   "chromosome": [int(v) for mv in best_moves for v in mv] + [-1]}, open(out, "w"))
        print("saved", out)


if __name__ == "__main__":
    main()
