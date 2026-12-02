"""fast_tabu.py: Tabu Search on the fast exact simulator (same state, proposals and bookkeeping as fast_sa.py).

One iteration = sample K candidate commands (a misplaced cube with probability p_mis, otherwise any cube),
PEEK where each one would move its cube, drop the candidates that would put the cube back on the cell it
left less than `tenure` iterations ago (tabu), and apply the BEST remaining one (lowest exact L1 change) even
if it makes things worse. Aspiration: a tabu move is allowed if it puts the cube on its matched target cell.
Only the chosen move pays for the connectivity check. Rematching and the best-solution bookkeeping are the
same as in fast_sa.py, so the algorithms differ only in the acceptance rule.

CLI: python fast_tabu.py ISS --seed 0 --iters 200000 --k 8 --tenure 30
"""
import argparse
import os
import time

import numpy as np
from numba import njit

from fastcubes import FastCubes, peek_move, stays_connected, commit_move, DX, DY, DZ
from fast_sa import Context, seed_rng, ALPHA, load_moves
from annealing_v5 import official_result, save_solution, append_csv


@njit(cache=True)
def tabu_chunk(grid, pos, tgt, dist, flags, types, tgt_type_grid, pool, pool_pos, st, bestobj,
               mv_cube, mv_cmd, tabu_pos, tabu_until, queue, visit, stampbox, nbbuf,
               offs, occ_mask, emp_mask, opts, disp, dx, dy, dz,
               it0, total, kcand, tenure, p_mis, rematch_every, max_cmds, alpha):
    n = pos.shape[0]
    sy = grid.shape[1]
    sz = grid.shape[2]
    it = it0
    while it < total:
        if st[2] >= max_cmds - 2 or st[6] >= rematch_every:
            break
        it += 1
        best_delta = 1000000
        bc = -1
        bcmd = 0
        bnx = 0
        bny = 0
        bnz = 0
        bnd = 0
        ties = 0
        for j in range(kcand):
            if st[5] > 0 and np.random.random() < p_mis:
                c = pool[int(np.random.random() * st[5])]
            else:
                c = np.random.randint(0, n)
            cmd = np.random.randint(0, 6)
            ok, nx, ny, nz = peek_move(grid, pos, c, cmd, offs, occ_mask, emp_mask, opts, disp)
            if not ok:
                continue
            nd = abs(nx - tgt[c, 0]) + abs(ny - tgt[c, 1]) + abs(nz - tgt[c, 2])
            if tabu_until[c] > it and tabu_pos[c] == (nx * sy + ny) * sz + nz and nd != 0:
                continue
            delta = nd - dist[c]
            if delta < best_delta:
                best_delta = delta
                ties = 1
            elif delta == best_delta:
                ties += 1
                if np.random.random() * ties >= 1.0:
                    continue
            else:
                continue
            bc = c
            bcmd = cmd
            bnx = nx
            bny = ny
            bnz = nz
            bnd = nd
        if bc < 0:
            continue
        if not stays_connected(grid, pos, bc, queue, visit, stampbox, nbbuf, dx, dy, dz):
            continue
        old_d = dist[bc]
        tabu_pos[bc] = (pos[bc, 0] * sy + pos[bc, 1]) * sz + pos[bc, 2]
        tabu_until[bc] = it + tenure
        commit_move(grid, pos, bc, bnx, bny, bnz)
        mv_cube[st[2]] = bc
        mv_cmd[st[2]] = bcmd
        st[2] += 1
        st[1] += bnd - old_d
        dist[bc] = bnd
        if old_d == 0:
            pool_pos[bc] = st[5]
            pool[st[5]] = bc
            st[5] += 1
        elif bnd == 0:
            i = pool_pos[bc]
            last = pool[st[5] - 1]
            pool[i] = last
            pool_pos[last] = i
            st[5] -= 1
            pool_pos[bc] = -1
        flag = 1 if tgt_type_grid[bnx, bny, bnz] == types[bc] else 0
        if flag != flags[bc]:
            st[0] += 1 if flag == 1 else -1
            flags[bc] = flag
        obj = (1.0 - alpha) * st[0] / n + alpha * (1.0 - st[2] / max_cmds)
        if obj > bestobj[0]:
            bestobj[0] = obj
            st[3] = st[2]
            st[4] = st[0]
        st[6] += 1
    return it


def tabu(ctx, seed, iters, kcand=8, tenure=30, p_mis=0.5, rematch_every=200, verbose=False):
    n, max_cmds = ctx.n, ctx.max_cmds
    sim = FastCubes(ctx.init, extra_positions=ctx.target_positions)
    mv_cube = np.zeros(max_cmds + 8, dtype=np.int64)
    mv_cmd = np.zeros(max_cmds + 8, dtype=np.int64)
    pos = sim.pos
    flags = (ctx.tgt_type_grid[pos[:, 0], pos[:, 1], pos[:, 2]] == ctx.types).astype(np.int64)
    tgt = np.zeros_like(pos)
    dist = np.zeros(n, dtype=np.int64)
    pool = np.zeros(n, dtype=np.int64)
    pool_pos = np.full(n, -1, dtype=np.int64)
    tabu_pos = np.full(n, -1, dtype=np.int64)
    tabu_until = np.zeros(n, dtype=np.int64)
    st = np.zeros(8, dtype=np.int64)
    bestobj = np.zeros(1)

    def refresh():
        tgt[:] = ctx.rematch(pos, flags.astype(bool))
        dist[:] = np.abs(pos - tgt).sum(axis=1)
        mis = np.flatnonzero(dist > 0)
        pool[:len(mis)] = mis
        pool_pos[:] = -1
        pool_pos[mis] = np.arange(len(mis))
        st[1] = dist.sum()
        st[5] = len(mis)

    refresh()
    st[0] = flags.sum()
    st[3], st[4] = 0, st[0]
    bestobj[0] = (1 - ALPHA) * st[0] / n + ALPHA
    seed_rng(seed)
    occ_mask, emp_mask, opts, offs, disp = sim.tables
    it = 0
    started = time.time()
    while it < iters and st[2] < max_cmds - 2:
        st[6] = 0
        it = tabu_chunk(sim.grid, sim.pos, tgt, dist, flags, ctx.types, ctx.tgt_type_grid, pool,
                        pool_pos, st, bestobj, mv_cube, mv_cmd, tabu_pos, tabu_until, sim.queue,
                        sim.visit, sim.stampbox, sim.nbbuf, offs, occ_mask, emp_mask, opts, disp,
                        DX, DY, DZ, it, iters, kcand, tenure, p_mis, rematch_every, max_cmds, ALPHA)
        refresh()
        if verbose and it % max(1, iters // 20) < rematch_every:
            print(f"it={it:9d} E={st[1]:5d} C={st[0]:4d} L={st[2]:6d} | best C={st[4]} L={st[3]}", flush=True)
    best_len = int(st[3])
    return {"f": ctx.f_of(int(st[4]), best_len), "C": int(st[4]), "L": best_len,
            "cube": mv_cube[:best_len].copy(), "cmd": mv_cmd[:best_len].copy(),
            "seconds": time.time() - started, "trials_done": int(it) * kcand}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problem", nargs="?", default="ISS")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=200000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tenure", type=int, default=30)
    ap.add_argument("--p-mis", type=float, default=0.5)
    ap.add_argument("--tag", default="t1")
    a = ap.parse_args()
    ctx = Context(a.problem)
    r = tabu(ctx, a.seed, a.iters, a.k, a.tenure, a.p_mis, verbose=True)
    moves = list(zip(r["cube"].tolist(), r["cmd"].tolist()))
    f, c = official_result(ctx.udp, moves, ctx.udp.initial_cube_types, ctx.target_positions,
                           ctx.udp.target_cube_types, ctx.num_types)
    print(f"=== RESULT fasttabu {a.tag} ({a.problem}) === f={f:.5f} C={c}/{ctx.n} L={len(moves)} "
          f"time={r['seconds']:.1f}s")
    if c != r["C"]:
        print(f"WARNING: tracked C={r['C']} differs from official C={c}")


if __name__ == "__main__":
    main()
