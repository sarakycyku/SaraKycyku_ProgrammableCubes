"""complexity_report.py: static table of the time and space complexity of both algorithms,
plus the best stored result of every algorithm on every problem (verified with the official simulator).
No search is run, so it finishes in a few seconds.

Usage:  python complexity_report.py
Writes results/complexity_report.csv
"""
import csv
import json
import os

import numpy as np

PROBLEMS = ["ISS", "JWST", "Enterprise"]

COMPLEXITY = {
    "Simulated Annealing": ("O(I + A*n + (L/200)*sum(n_t^3) + w*V) per seed, x S seeds", "O(V + n + M)"),
    "Evolution Strategy": ("O(G * lam * B / W),  B = O(w*V + A*n)", "O(W*V + lam*n + M)"),
}
LEGEND = [
    "n = cubes, V = grid cells (bounding box), M = command budget, k = cube types, n_t = cubes of type t",
    "w = wrong cubes, A = accepted commands (<= M), L = commands in the solution, I = proposals",
    "S = seeds, G = generations, lam = children per generation, W = worker processes, B = cost of one decoding",
]
FILES = {
    "Simulated Annealing": {"ISS": "solutions/iss_unfreeze_candidate.json",
                            "JWST": "solutions/jwst_unfreeze_candidate.json",
                            "Enterprise": "solutions/enterprise_pipeline_best.json"},
    "Evolution Strategy": {"ISS": "solutions/iss_evolve_best.json",
                           "JWST": "solutions/jwst_evolve_best.json",
                           "Enterprise": "solutions/enterprise_evolve_best.json"},
}


def best_of(ctx, path):
    from annealing_v5 import official_result
    if not os.path.exists(path):
        return None
    ch = [int(v) for v in json.load(open(path))["chromosome"] if int(v) != -1]
    moves = list(zip(ch[0::2], ch[1::2]))
    f, c = official_result(ctx.udp, moves, ctx.udp.initial_cube_types, ctx.target_positions,
                           ctx.udp.target_cube_types, ctx.num_types)
    return f, int(c), len(moves)


def grid_cells(ctx):
    pts = np.vstack([np.asarray(ctx.init), np.asarray(ctx.target_positions)])
    return int(np.prod(pts.max(axis=0) - pts.min(axis=0) + 1))


def main():
    from fast_sa import Context
    print("\n".join(LEGEND))
    print("\nCOMPLEXITY")
    for algo, (t, s) in COMPLEXITY.items():
        print(f"  {algo}\n    time : {t}\n    space: {s}")

    rows = []
    print("\nPROBLEM SIZES AND BEST RESULTS (official simulator)")
    head = f"{'Problem':<11}{'n':>6}{'V':>9}{'M':>8}{'k':>4}  {'Algorithm':<20}{'f':>10}{'C':>14}{'L':>8}"
    print(head)
    print("-" * len(head))
    for p in PROBLEMS:
        ctx = Context(p)
        n, V, M, k = ctx.n, grid_cells(ctx), ctx.max_cmds, int(ctx.num_types)
        for algo in COMPLEXITY:
            b = best_of(ctx, FILES[algo][p])
            f, c, L = b if b else (float("nan"), 0, 0)
            print(f"{p:<11}{n:>6}{V:>9}{M:>8}{k:>4}  {algo:<20}{f:>10.5f}{f'{c}/{n}':>14}{L:>8}")
            rows.append(dict(problem=p, algorithm=algo, n=n, V=V, M=M, k=k, time_complexity=COMPLEXITY[algo][0],
                             space_complexity=COMPLEXITY[algo][1], best_f=round(f, 5), best_C=c, best_L=L))
    os.makedirs("results", exist_ok=True)
    with open("results/complexity_report.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nsaved results/complexity_report.csv")


if __name__ == "__main__":
    main()