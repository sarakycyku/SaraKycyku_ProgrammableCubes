"""construct.py: constructive solver (build the target shape cube by cube) on the fast exact simulator.

Instead of searching over random moves, it places one cube at a time. For every candidate cube a breadth-first
search (all other cubes fixed, exact rules) finds every free target cell of the cube's type that it can reach and
the shortest path to it. A target cell is scored by
    score = path length + walled * (number of occupied face neighbours of the target cell),
so cells that are about to be walled in (many occupied neighbours) are filled first and are not sealed away
from the cubes that still have to arrive. The cube/cell pair with the lowest score is applied. When no cube can
reach a free target, helper moves are tried (kick and repair from endgame.py).
Random noise in the score plus many seeds give different build orders; the best by C is kept and pruned.

Usage:  python construct.py ISS --seeds 200 --walled 1.0 --workers 2
Saves solutions/<problem>_construct_best.json only if better than the stored file.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from numba import njit

from fastcubes import FastCubes, peek_move, stays_connected, DX, DY, DZ
from fast_sa import Context
from endgame import Endgame
from annealing_v5 import official_result


@njit(cache=True)
def bfs_all(grid, pos, c, ctype, tgt_type_grid, seen, stamp, parent, pcmd, depth, queue,
            cq, visit, stampbox, nbbuf, offs, occ_mask, emp_mask, opts, disp, dx, dy, dz,
            max_nodes, goals):
    """BFS of cube c over positions reachable by legal pivots (others fixed).
    Writes every reachable FREE target cell of type ctype into goals; returns how many."""
    sx, sy, sz = grid.shape
    x0 = pos[c, 0]
    y0 = pos[c, 1]
    z0 = pos[c, 2]
    start = (x0 * sy + y0) * sz + z0
    grid[x0, y0, z0] = -1
    stamp[0] += 1
    st = stamp[0]
    seen[start] = st
    parent[start] = -1
    depth[start] = 0
    queue[0] = start
    qh = 0
    qt = 1
    ng = 0
    x = x0
    y = y0
    z = z0
    while qh < qt and qt < max_nodes:
        cur = queue[qh]
        qh += 1
        x = cur // (sy * sz)
        y = (cur // sz) % sy
        z = cur % sz
        pos[c, 0] = x
        pos[c, 1] = y
        pos[c, 2] = z
        grid[x, y, z] = c
        for cmd in range(6):
            ok, nx, ny, nz = peek_move(grid, pos, c, cmd, offs, occ_mask, emp_mask, opts, disp)
            if not ok:
                continue
            q = (nx * sy + ny) * sz + nz
            if seen[q] == st:
                continue
            if not stays_connected(grid, pos, c, cq, visit, stampbox, nbbuf, dx, dy, dz):
                continue
            seen[q] = st
            parent[q] = cur
            pcmd[q] = cmd
            depth[q] = depth[cur] + 1
            queue[qt] = q
            qt += 1
            if tgt_type_grid[nx, ny, nz] == ctype and grid[nx, ny, nz] < 0:
                goals[ng] = q
                ng += 1
        grid[x, y, z] = -1
    pos[c, 0] = x0
    pos[c, 1] = y0
    pos[c, 2] = z0
    grid[x0, y0, z0] = c
    return ng


@njit(cache=True)
def neighbours_occupied(grid, q, dx, dy, dz):
    sx, sy, sz = grid.shape
    x = q // (sy * sz)
    y = (q // sz) % sy
    z = q % sz
    n = 0
    for d in range(6):
        if grid[x + dx[d], y + dy[d], z + dz[d]] >= 0:
            n += 1
    return n


class Constructor(Endgame):
    def __init__(self, ctx, seed=0, walled=1.0, noise=0.5, sample=24, max_nodes=200000, prio=None):
        super().__init__(ctx, [], max_nodes=max_nodes, seed=seed)
        self.walled = walled
        self.noise = noise
        self.sample = sample
        self.prio = prio
        size = self.sim.grid.size
        self.depth = np.zeros(size, dtype=np.int64)
        self.goals = np.zeros(size, dtype=np.int64)

    def explore(self, c):
        sim, ctx = self.sim, self.ctx
        occ_mask, emp_mask, opts, offs, disp = sim.tables
        return bfs_all(sim.grid, sim.pos, int(c), int(ctx.types[c]), ctx.tgt_type_grid, self.seen,
                       self.stamp, self.parent, self.pcmd, self.depth, self.queue, sim.queue, sim.visit,
                       sim.stampbox, sim.nbbuf, offs, occ_mask, emp_mask, opts, disp, DX, DY, DZ,
                       self.max_nodes, self.goals)

    def path_to(self, goal):
        cmds = []
        node = int(goal)
        while self.parent[node] >= 0:
            cmds.append(int(self.pcmd[node]))
            node = int(self.parent[node])
        return cmds[::-1]

    def step(self):
        """Place one cube. Returns True if a cube was placed."""
        wrong = np.flatnonzero(~self.flags())
        if len(wrong) == 0:
            return False
        if len(wrong) > self.sample:
            wrong = self.rng.choice(wrong, self.sample, replace=False)
        cands = []
        for c in wrong:
            ng = self.explore(c)
            if ng == 0:
                continue
            goals = self.goals[:ng].copy()
            for g in goals:
                score = (self.depth[g] + self.walled * neighbours_occupied(self.sim.grid, int(g), DX, DY, DZ)
                         + self.noise * self.rng.random()
                         + (0.0 if self.prio is None else self.prio[int(g)]))
                cands.append((score, int(c), int(g)))
        best = None
        if cands:
            cands.sort(key=lambda t: t[0])
            score, c, g = cands[0]
            self.explore(c)
            best = (score, c, self.path_to(g))
        if best is None:
            # fall back: try every wrong cube (the sample may have missed the movable ones)
            for c in np.flatnonzero(~self.flags()):
                ng = self.explore(c)
                if ng:
                    g = self.goals[int(self.rng.integers(ng))]
                    best = (0, int(c), self.path_to(g))
                    break
        if best is None:
            return False
        _, c, cmds = best
        if len(self.moves) + len(cmds) > self.budget:
            return False
        for m in cmds:
            assert self.sim.apply(c, m) == 1
            self.moves.append((c, m))
        return True

    def build(self):
        while self.step():
            pass
        return self.correct()


_ctx = None


def init(problem):
    global _ctx
    _ctx = Context(problem)


def run(job):
    seed, walled, noise, kicks, sample, kick_seconds = job
    eg = Constructor(_ctx, seed=seed, walled=walled, noise=noise, sample=sample)
    c = eg.build()
    if kicks:
        eg.kick_and_repair(kicks, depth=2, radius=3, verbose=False, time_limit=kick_seconds)
        c = eg.correct()
    return seed, c, eg.moves


def prune_job(job):
    seed, moves, minutes = job
    from fast_prune import Pruner
    return seed, Pruner(_ctx).prune(moves, time.time() + minutes * 60, verbose=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--walled", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--sample", type=int, default=24, help="wrong cubes examined per placement")
    ap.add_argument("--kick-seconds", type=float, default=120, help="time limit of the kick phase per seed")
    ap.add_argument("--top", type=int, default=4, help="prune the best N seeds")
    ap.add_argument("--prune-minutes", type=float, default=5)
    ap.add_argument("--kicks", type=int, default=0, help="kick-and-repair iterations after the greedy build")
    a = ap.parse_args()
    t = time.time()
    with Pool(a.workers, initializer=init, initargs=(a.problem,)) as pool:
        res = pool.map(run, [(s, a.walled, a.noise, a.kicks, a.sample, a.kick_seconds) for s in range(a.seed0, a.seed0 + a.seeds)], chunksize=1)
    cs = [r[1] for r in res]
    ctx = Context(a.problem)
    res.sort(key=lambda r: (-r[1], len(r[2])))
    print(f"{a.problem}: {a.seeds} seeds, {time.time() - t:.0f}s | C mean {np.mean(cs):.1f} max {max(cs)}", flush=True)
    with Pool(a.workers, initializer=init, initargs=(a.problem,)) as pool:
        pruned = pool.map(prune_job, [(r[0], r[2], a.prune_minutes) for r in res[:a.top]], chunksize=1)
    best = None
    for seed, moves in pruned:
        f, c = official_result(ctx.udp, moves, ctx.udp.initial_cube_types, ctx.target_positions,
                               ctx.udp.target_cube_types, ctx.num_types)
        print(f"  seed {seed}: C={c} L={len(moves)} f={f:.5f}")
        if best is None or f < best[0]:
            best = (f, c, moves, seed)
    f, c, moves, seed = best
    best = (seed, c, moves)
    print(f"BEST {a.problem}: f={f:.5f} C={c} L={len(moves)} (seed {seed}) | total {time.time() - t:.0f}s")
    out = f"solutions/{a.problem.lower()}_construct_best.json"
    os.makedirs("solutions", exist_ok=True)
    old = json.load(open(out))["fitness"] if os.path.exists(out) else 1e9
    if f < old:
        json.dump({"problem": a.problem, "fitness": f, "C": int(c), "L": len(best[2]), "seed": best[0],
                   "chromosome": [int(v) for mv in best[2] for v in mv] + [-1]}, open(out, "w"))
        print("saved", out)


if __name__ == "__main__":
    main()