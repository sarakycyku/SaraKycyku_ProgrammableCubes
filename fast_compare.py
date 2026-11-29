"""fast_compare.py: fair comparison of Simulated Annealing, Tabu Search and Random Restart Local Search
(hill climbing) on the fast exact simulator.

All three use the same simulator, the same proposals (misplaced cube with probability p_mis, random command),
the same exact L1 objective with rematching, the same command budget and the same seeds. They differ only in
the acceptance rule:
  SA    Metropolis, temperature 0.5 -> 0.25 (cooled by command usage)
  RRLS  hill climbing (temperature 0.01: only non-worsening moves), every seed is a random restart
  Tabu  best of K=16 candidates, forced move, tabu tenure 100 iterations (fast_tabu.py)
Each result is reported in three stages: raw search, + exact BFS repair (endgame.py), + pruning (fast_prune.py),
always scored with the OFFICIAL simulator.

Usage:  python fast_compare.py ISS JWST Enterprise --seeds 10 --workers 4 --prune-minutes 10
Writes results/fast_comparison.csv (one row per run and stage) and and results/fast_compare_<problem>.png.
"""
import argparse
import csv
import os
import statistics
import time
from multiprocessing import Pool

ALGOS = ("SA", "RRLS", "Tabu")
STAGES = ("raw", "repair", "pruned")
ITERS = {"ISS": 400000, "JWST": 2000000, "Enterprise": 4000000}
HILL_TRIALS = {"ISS": 3000000, "JWST": 20000000, "Enterprise": 40000000}
_ctx = None
_cfg = {}


def init(problem, cfg):
    global _ctx, _cfg
    from fast_sa import Context
    _ctx = Context(problem)
    _cfg = cfg


def official(moves):
    from annealing_v5 import official_result
    c = _ctx
    return official_result(c.udp, moves, c.udp.initial_cube_types, c.target_positions,
                           c.udp.target_cube_types, c.num_types)


def run(job):
    from fast_sa import anneal
    from fast_tabu import tabu
    from endgame import Endgame
    from fast_prune import Pruner
    algo, seed = job
    p = _ctx.problem
    if algo == "SA":
        r = anneal(_ctx, seed, 50000000, 0.5, 0.25, 0.5, 0.1)
    elif algo == "RRLS":
        r = anneal(_ctx, seed, HILL_TRIALS[p], 0.01, 0.01, 0.5, 0.1)
    else:
        r = tabu(_ctx, seed, ITERS[p], 16, 100)
    rows = []
    moves = list(zip(r["cube"].tolist(), r["cmd"].tolist()))
    f, c = official(moves)
    rows.append((p, algo, seed, "raw", f, c, len(moves), r["seconds"]))
    t = time.time()
    eg = Endgame(_ctx, moves, seed=seed)
    eg.repair()
    f, c = official(eg.moves)
    rows.append((p, algo, seed, "repair", f, c, len(eg.moves), r["seconds"] + time.time() - t))
    if _cfg["prune_minutes"] > 0:
        t = time.time()
        pruned = Pruner(_ctx).prune(eg.moves, time.time() + _cfg["prune_minutes"] * 60, verbose=False)
        f, c = official(pruned)
        rows.append((p, algo, seed, "pruned", f, c, len(pruned), rows[-1][-1] + time.time() - t))
    return rows


def plot(problem, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stages = [s for s in STAGES if any(r["stage"] == s for r in rows)]
    fig, axes = plt.subplots(1, len(stages), figsize=(4.2 * len(stages), 4.2), sharey=True)
    if len(stages) == 1:
        axes = [axes]
    colors = {"SA": "#1f77b4", "RRLS": "#9aa0a6", "Tabu": "#ff7f0e"}
    for ax, stage in zip(axes, stages):
        data = [[-r["f"] for r in rows if r["stage"] == stage and r["algo"] == a] for a in ALGOS]
        box = ax.boxplot(data, patch_artist=True, showmeans=True)
        ax.set_xticks(range(1, len(ALGOS) + 1))
        ax.set_xticklabels(ALGOS)
        for patch, a in zip(box["boxes"], ALGOS):
            patch.set_facecolor(colors[a])
            patch.set_alpha(0.7)
        ax.set_title({"raw": "Raw search", "repair": "+ BFS repair", "pruned": "+ pruning"}[stage])
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("score = -f (higher is better)")
    fig.suptitle(f"{problem}: SA vs Tabu Search vs Random Restart Local Search")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problems", nargs="*", default=["ISS"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--prune-minutes", type=float, default=10, help="0 = skip pruning")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    allrows = []
    for problem in a.problems:
        t = time.time()
        jobs = [(al, s) for s in range(a.seed0, a.seed0 + a.seeds) for al in ALGOS]
        with Pool(a.workers, initializer=init, initargs=(problem, {"prune_minutes": a.prune_minutes})) as pool:
            res = [row for rows in pool.imap_unordered(run, jobs, chunksize=1) for row in rows]
        recs = [dict(problem=r[0], algo=r[1], seed=r[2], stage=r[3], f=r[4], C=r[5], L=r[6], seconds=r[7])
                for r in res]
        allrows += recs
        print(f"\n{problem} ({time.time() - t:.0f} s)")
        print(f"{'stage':8s} {'algo':5s} {'mean f':>9s} {'std':>7s} {'best f':>9s} {'mean C':>8s} {'mean L':>8s} {'s/run':>7s}")
        for stage in STAGES:
            for al in ALGOS:
                rs = [r for r in recs if r["stage"] == stage and r["algo"] == al]
                if rs:
                    fs = [r["f"] for r in rs]
                    print(f"{stage:8s} {al:5s} {statistics.mean(fs):9.4f} "
                          f"{statistics.pstdev(fs):7.4f} {min(fs):9.4f} "
                          f"{statistics.mean(r['C'] for r in rs):8.1f} {statistics.mean(r['L'] for r in rs):8.0f} "
                          f"{statistics.mean(r['seconds'] for r in rs):7.1f}")
        plot(problem, recs, f"results/fast_compare_{problem.lower()}.png")
    path = "results/fast_comparison.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(allrows[0]))
        if new:
            w.writeheader()
        w.writerows(allrows)
    print("\nsaved", path)


if __name__ == "__main__":
    main()
