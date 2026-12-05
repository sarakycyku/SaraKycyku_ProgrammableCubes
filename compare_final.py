"""compare_final.py: final comparison of the two algorithms, scored with the OFFICIAL simulator.

  Algorithm A  Simulated Annealing pipeline   (fast_sa.py + BFS repair + helper moves + pruning)
  Algorithm B  Evolution Strategy             (evolve.py: evolves build priorities, BFS builder, kicks, pruning)

Edit FILES below if your solution files have other names. A missing file is skipped.
Run:  python compare_final.py      Writes results/comparison_final.csv and results/compare_final.png
"""
import csv, json, os
import numpy as np
from programmable_cubes_UDP import programmable_cubes_UDP
from annealing_v5 import official_result

FILES = {
    "Simulated Annealing": {"ISS": "solutions/iss_unfreeze_candidate.json",
                            "JWST": "solutions/jwst_unfreeze_candidate.json",
                            "Enterprise": "solutions/enterprise_pipeline_best.json"},
    "Evolution Strategy": {"ISS": "solutions/iss_evolve_best.json",
                           "JWST": "solutions/jwst_evolve_best.json",
                           "Enterprise": "solutions/enterprise_evolve_best.json"},
}
PROBLEMS = ["ISS", "JWST", "Enterprise"]


def load_moves(path):
    data = json.load(open(path, encoding="utf-8"))
    ch = data["chromosome"] if isinstance(data, dict) else data
    ch = [int(v) for v in ch]
    return [(ch[i], ch[i + 1]) for i in range(0, len(ch) - 1, 2) if ch[i] != -1]


rows = []
for problem in PROBLEMS:
    udp = programmable_cubes_UDP(problem)
    target_pos = udp.target_cube_positions
    for algo, paths in FILES.items():
        path = paths.get(problem)
        if not path or not os.path.exists(path):
            print(f"skip {algo} / {problem}: {path} not found")
            continue
        moves = load_moves(path)
        f, c = official_result(udp, moves, udp.initial_cube_types, target_pos, udp.target_cube_types,
                               int(udp.initial_cube_types.max()) + 1)
        rows.append({"problem": problem, "algorithm": algo, "f": float(f), "C": int(c),
                     "n": len(udp.initial_cube_types), "L": len(moves), "file": path})
        print(f"{problem:11s} {algo:20s} f={f:.5f} C={c}/{len(udp.initial_cube_types)} L={len(moves)}")

os.makedirs("results", exist_ok=True)
with open("results/comparison_final.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

colors = {"Simulated Annealing": "#9aa0a6", "Evolution Strategy": "#1f77b4"}
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, key, title in zip(axes, ["f", "C", "L"], ["Score -f (higher is better)", "Correct cubes C / n (higher is better)",
                                                    "Commands L (lower is better)"]):
    width = 0.38
    for i, algo in enumerate(FILES):
        vals, xs = [], []
        for j, problem in enumerate(PROBLEMS):
            r = next((r for r in rows if r["problem"] == problem and r["algorithm"] == algo), None)
            if r:
                v = -r["f"] if key == "f" else (r["C"] / r["n"] if key == "C" else r["L"])
                vals.append(v); xs.append(j + (i - 0.5) * width)
        bars = ax.bar(xs, vals, width, label=algo, color=colors[algo])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}" if key != "L" else f"{int(v)}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(PROBLEMS); ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    if key != "L":
        ax.set_ylim(0, 1.08)
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Simulated Annealing vs Evolution Strategy (official simulator)")
fig.tight_layout()
fig.savefig("results/compare_final.png", dpi=160)
print("saved results/comparison_final.csv and results/compare_final.png")
