
"""Targeted beam search for freeing cubes that single-cube endgame BFS cannot place."""
import argparse
import json
import time

import numpy as np

from fast_sa import Context, load_moves
from fastcubes import FastCubes
from endgame import Endgame
from fast_prune import Pruner
from annealing_v5 import official_result


def load_solution(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data, load_moves(path)


def correct_flags(ctx, sim):
    p = sim.pos
    return ctx.tgt_type_grid[p[:, 0], p[:, 1], p[:, 2]] == ctx.types


def candidate_helpers(ctx, eg, target):
    pos = eg.sim.pos
    wrong = ~eg.flags()
    # Include nearby cubes around both the target cube and its nearest free same-type goal.
    goals = np.flatnonzero(ctx.target_types == ctx.types[target])
    occupied = {tuple(p) for p in pos}
    free = [ctx.target_g[g] for g in goals if tuple(ctx.target_g[g]) not in occupied]
    anchors = [pos[target]]
    if free:
        anchors.append(min(free, key=lambda q: int(np.abs(q - pos[target]).sum())))
    mask = np.zeros(ctx.n, dtype=bool)
    for anchor in anchors:
        mask |= np.max(np.abs(pos - anchor), axis=1) <= 3
    ids = np.flatnonzero(mask)
    # Prioritize misplaced cubes and cubes occupying a goal cell of another type.
    goal_types = ctx.tgt_type_grid[pos[:, 0], pos[:, 1], pos[:, 2]]
    ids = sorted(ids.tolist(), key=lambda c: (not wrong[c], goal_types[c] < 0 or goal_types[c] == ctx.types[c], c))
    return ids


def legal_moves(eg, cube):
    found = []
    for cmd in range(6):
        snap = eg.sim.pos[cube].copy()
        if eg.sim.apply(int(cube), cmd):
            eg.sim.grid[tuple(eg.sim.pos[cube])] = -1
            eg.sim.pos[cube] = snap
            eg.sim.grid[tuple(snap)] = cube
            found.append((int(cube), cmd))
    return found


def mobility(eg, flags):
    total = 0
    for c in np.flatnonzero(~flags):
        total += len(legal_moves(eg, int(c)))
    return total


def evaluate_sequence(ctx, base_moves, seq, max_nodes):
    trial = Endgame(ctx, base_moves + seq, max_nodes=max_nodes, seed=0)
    if trial.illegal:
        return None
    before = trial.correct()
    after = trial.repair()
    return (after, trial.moves, before)


def search(ctx, moves, time_limit, beam_width, max_nodes, max_depth, max_trials):
    start = time.monotonic()
    accepted = tried = 0
    eg = Endgame(ctx, moves, max_nodes=max_nodes, seed=0)
    if eg.illegal:
        raise ValueError(f"starting solution contains {eg.illegal} illegal moves")
    # First ensure all ordinary one-cube improvements are already included.
    eg.repair()
    while time.monotonic() - start < time_limit and tried < max_trials:
        flags = eg.flags()
        if flags.all():
            break
        wrong = np.flatnonzero(~flags)
        # Prioritize wrong cubes occupying another type's target, then zero-mobility cubes.
        goal_types = ctx.tgt_type_grid[eg.sim.pos[:, 0], eg.sim.pos[:, 1], eg.sim.pos[:, 2]]
        order = sorted(wrong.tolist(), key=lambda c: (goal_types[c] < 0 or goal_types[c] == ctx.types[c],
                                                       len(legal_moves(eg, c)), c))
        improved = False
        for target in order:
            if time.monotonic() - start >= time_limit or tried >= max_trials:
                break
            helpers = candidate_helpers(ctx, eg, target)
            # Beam entries carry only a move sequence; every state is replayed exactly.
            beam = [((), eg.sim.pos.copy(), eg.sim.grid.copy())]
            seen = set()
            for depth in range(1, max_depth + 1):
                candidates = []
                for seq, pos, grid in beam:
                    if time.monotonic() - start >= time_limit or tried >= max_trials:
                        break
                    local = Endgame(ctx, eg.moves, max_nodes=max_nodes)
                    local.sim.pos[:] = pos
                    local.sim.grid[:] = grid
                    for helper in helpers:
                        for _, cmd in legal_moves(local, helper):
                            # legal_moves restores; apply the selected exact move.
                            if local.sim.apply(helper, cmd) != 1:
                                continue
                            new_seq = seq + ((helper, cmd),)
                            key = (tuple(map(tuple, local.sim.pos.tolist())), new_seq[-1])
                            if key in seen:
                                local.sim.pos[:] = pos
                                local.sim.grid[:] = grid
                                continue
                            seen.add(key)
                            flags2 = local.flags()
                            mob = mobility(local, flags2)
                            path_bonus = 1 if local.bfs(target) else 0
                            score = (path_bonus, mob, int(flags2.sum()))
                            candidates.append((score, new_seq, local.sim.pos.copy(), local.sim.grid.copy()))
                            local.sim.pos[:] = pos
                            local.sim.grid[:] = grid
                            tried += 1
                            if tried >= max_trials:
                                break
                        if tried >= max_trials:
                            break
                candidates.sort(key=lambda item: item[0], reverse=True)
                beam = [(s, p, g) for _, s, p, g in candidates[:beam_width]]
                # Test ranked sequences, including sequences where C temporarily falls.
                for seq, _, _ in beam:
                    if time.monotonic() - start >= time_limit:
                        break
                    result = evaluate_sequence(ctx, eg.moves, list(seq), max_nodes)
                    if result is None:
                        continue
                    c_after, candidate_moves, _ = result
                    if c_after > eg.correct() and len(candidate_moves) <= ctx.max_cmds - 2:
                        # Prune each accepted gain, and require official fitness to agree.
                        pruned = Pruner(ctx).prune(candidate_moves, time.monotonic() + 1.0, verbose=False)
                        f, official_c = official_result(ctx.udp, pruned, ctx.udp.initial_cube_types,
                                                        ctx.target_positions, ctx.udp.target_cube_types,
                                                        ctx.num_types)
                        if official_c != c_after:
                            raise RuntimeError(f"C mismatch: tracked={c_after}, official={official_c}")
                        eg = Endgame(ctx, pruned, max_nodes=max_nodes)
                        accepted += 1
                        improved = True
                        print(f"GAIN C={official_c} L={len(pruned)} f={f:.8f} tried={tried} "+
                              f"accepted={accepted} elapsed={time.monotonic()-start:.1f}s", flush=True)
                        break
                if improved or not beam:
                    break
            if improved:
                break
        if not improved:
            break
    return eg.moves, tried, accepted, time.monotonic() - start


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("problem", choices=["ISS", "JWST", "Enterprise"])
    ap.add_argument("--start", default=None)
    ap.add_argument("--time-limit", type=float, default=1800)
    ap.add_argument("--beam-width", type=int, default=20)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--max-trials", type=int, default=200000)
    ap.add_argument("--max-nodes", type=int, default=2000000)
    args = ap.parse_args()

    ctx = Context(args.problem)
    path = args.start or f"solutions/{args.problem.lower()}_pipeline_best.json"
    data, moves = load_solution(path)
    f0, c0 = official_result(ctx.udp, moves, ctx.udp.initial_cube_types, ctx.target_positions,
                             ctx.udp.target_cube_types, ctx.num_types)
    print(f"START {args.problem} f={f0:.8f} C={c0}/{ctx.n} L={len(moves)}", flush=True)
    improved_moves, tried, accepted, elapsed = search(ctx, moves, args.time_limit,
                                                       args.beam_width, args.max_nodes,
                                                       args.depth, args.max_trials)
    pruned = Pruner(ctx).prune(improved_moves, time.monotonic() + 60, verbose=False)
    f1, c1 = official_result(ctx.udp, pruned, ctx.udp.initial_cube_types, ctx.target_positions,
                             ctx.udp.target_cube_types, ctx.num_types)
    if c1 != Endgame(ctx, pruned).correct():
        raise RuntimeError("final tracked C differs from official udp.fitness C")
    print(f"RESULT {args.problem} f={f0:.8f}->{f1:.8f} C={c0}->{c1} L={len(moves)}->{len(pruned)} "
          f"tried={tried} accepted={accepted} seconds={elapsed:.1f}", flush=True)
    if f1 < f0:
        out = f"solutions/{args.problem.lower()}_unfreeze_candidate.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"problem": args.problem, "fitness": f1, "C": int(c1), "L": len(pruned),
                       "source": path, "chromosome": [v for move in pruned for v in move] + [-1]}, f)
        print(f"SAVED {out}", flush=True)


if __name__ == "__main__":
    main()
