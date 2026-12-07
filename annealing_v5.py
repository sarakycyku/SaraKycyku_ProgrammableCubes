"""Shared helpers: optimal rematching of misplaced cubes, official verification of a solution,
and saving results with a file lock (several processes may write at the same time)."""
import csv
import json
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    import msvcrt  # Windows

    def acquire_lock(file_handle):
        file_handle.seek(0)
        msvcrt.locking(file_handle.fileno(), msvcrt.LK_LOCK, 1)

    def release_lock(file_handle):
        file_handle.seek(0)
        msvcrt.locking(file_handle.fileno(), msvcrt.LK_UNLCK, 1)
except ImportError:
    import fcntl  # Linux (for example, Kaggle)

    def acquire_lock(file_handle):
        fcntl.flock(file_handle.fileno(), fcntl.LOCK_EX)

    def release_lock(file_handle):
        fcntl.flock(file_handle.fileno(), fcntl.LOCK_UN)


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def make_rematch(types, target_positions, target_types, num_types):
    """Optimal L1 matching of the not-yet-correct cubes to the free targets of their type.

    Correct cubes keep their own position as target (distance 0), which is optimal."""
    type_cubes = [np.where(types == t)[0] for t in range(num_types)]
    type_target_pos = [target_positions[target_types == t] for t in range(num_types)]
    type_target_tuples = [[tuple(p) for p in pos.tolist()] for pos in type_target_pos]

    def rematch(positions, flags):
        assignment = positions.copy()
        for cube_type in range(num_types):
            all_idx = type_cubes[cube_type]
            wrong = ~flags[all_idx]
            idx = all_idx[wrong]
            if len(idx) == 0:
                continue
            occupied = {tuple(p) for p in positions[all_idx[~wrong]].tolist()}
            free = [k for k, tp in enumerate(type_target_tuples[cube_type]) if tp not in occupied]
            if len(free) == len(idx):
                targets = type_target_pos[cube_type][free]
            else:  # type counts do not match: fall back to the full matching
                idx = all_idx
                targets = type_target_pos[cube_type]
            costs = np.abs(positions[idx][:, None, :] - targets[None, :, :]).sum(axis=2)
            rows, cols = linear_sum_assignment(costs)
            assignment[idx[rows]] = targets[cols]
        return assignment

    return rematch


def official_result(udp, moves, types, target_positions, target_types, num_types):
    """Replay with the official simulator. Returns (fitness, number of correct cubes)."""
    chromosome = np.array([value for move in moves for value in move] + [-1], dtype=int)
    fitness = udp.fitness(chromosome)[0]
    final_positions = udp.final_cube_positions
    correct = 0
    for cube_type in range(num_types):
        final_set = {tuple(p) for p in final_positions[types == cube_type].tolist()}
        correct += sum(tuple(p) in final_set for p in
                       target_positions[target_types == cube_type].tolist())
    return fitness, correct


def locked(path, action):
    """Run action() while holding an exclusive lock stored next to path."""
    with open(path + ".lock", "a+b") as lock_file:
        if os.path.getsize(path + ".lock") == 0:
            lock_file.write(b"0")
            lock_file.flush()
        lock_file.seek(0)
        acquire_lock(lock_file)
        try:
            action()
        finally:
            lock_file.seek(0)
            release_lock(lock_file)


def append_csv(csv_path, headers, row):
    def write():
        is_empty = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if is_empty:
                writer.writerow(headers)
            writer.writerow(row)
    locked(csv_path, write)
    print("logged to", csv_path)


def save_solution(prefix, problem, tag, seed, run_data):
    """Per-seed file (kept if better) and one best-so-far file across seeds."""
    os.makedirs("solutions", exist_ok=True)
    fitness = run_data["fitness"]
    seed_path = f"solutions/{problem.lower()}_{prefix}_{tag}_seed_{seed}.json"
    best_path = f"solutions/{problem.lower()}_{prefix}_{tag}.json"
    better = True
    if os.path.exists(seed_path):
        with open(seed_path, encoding="utf-8") as source:
            better = fitness < json.load(source)["fitness"]
    if better:
        with open(seed_path, "w", encoding="utf-8") as handle:
            json.dump(run_data, handle, indent=2)
        print("saved", seed_path)
    else:
        print("not better than the stored run with this seed; not overwritten")

    def update_best():
        if os.path.exists(best_path):
            with open(best_path, encoding="utf-8") as source:
                if fitness >= json.load(source)["fitness"]:
                    print("best solution unchanged", best_path)
                    return
        with open(best_path, "w", encoding="utf-8") as handle:
            json.dump(run_data, handle, indent=2)
        print("updated best", best_path)

    locked(best_path, update_best)