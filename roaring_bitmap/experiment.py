"""Run the oracle test + benchmarks, write results/results.json and plots.

Usage:  python3 run_experiment.py
Plots land in docs/images/ and are drawn only from the measured results.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

from .benchmark import run_benchmarks, run_oracle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _plots(results, images_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(images_dir, exist_ok=True)
    random_res = [r for r in results if r["kind"] == "random"]
    clustered_res = [r for r in results if r["kind"] == "clustered"]

    # 1. Serialised size vs density (log-log), random + clustered roaring
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([r["density"] * 100 for r in random_res],
            [r["sizes_bytes"]["roaring"] / 1024 for r in random_res],
            "o-", label="Roaring (random)")
    ax.plot([r["density"] * 100 for r in clustered_res],
            [r["sizes_bytes"]["roaring"] / 1024 for r in clustered_res],
            "s-", label="Roaring (clustered)")
    ax.axhline(random_res[0]["sizes_bytes"]["naive_bitset"] / 1024,
               color="grey", linestyle="--", label="Naive bitset (fixed)")
    ax.plot([r["density"] * 100 for r in random_res],
            [r["sizes_bytes"]["python_set_approx"] / 1024 for r in random_res],
            "^--", label="Python set (approx)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Density (% of 4,194,304-value universe)")
    ax.set_ylabel("Size (KiB, log scale)")
    ax.set_title("Serialised size vs density (synthetic workloads)")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(images_dir, "size_vs_density.png"), dpi=150)
    plt.close(fig)

    # 2. AND/OR latency by workload: roaring vs set vs naive int
    labels = [r["name"] for r in results]
    x = range(len(labels)); width = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, key, label in [(-width, "and_roaring", "AND roaring"),
                               (0, "and_set", "AND python set"),
                               (width, "and_naive_int", "AND naive bitset (int)")]:
        ax.bar([i + offset for i in x],
               [max(r["latency_ms_median"][key], 1e-4) for r in results],
               width=width, label=label)
    ax.set_yscale("log")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Median latency (ms, log scale)")
    ax.set_title("AND latency by workload (median of 5 runs)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(images_dir, "and_latency_by_workload.png"), dpi=150)
    plt.close(fig)

    # 3. Container-type distribution per workload
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = [0] * len(results)
    for ctype, colour in [("array", "#4C72B0"), ("bitset", "#DD8452"),
                          ("run", "#55A868")]:
        counts = [r["container_stats_a"][ctype] for r in results]
        ax.bar(labels, counts, bottom=bottom, label=f"{ctype} containers",
               color=colour)
        bottom = [b + c for b, c in zip(bottom, counts)]
    ax.set_ylabel("Containers in bitmap A")
    ax.set_title("Container-type distribution by workload")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.grid(True, axis="y", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(images_dir, "container_distribution.png"), dpi=150)
    plt.close(fig)


def main():
    start = time.time()
    print("Running oracle differential test vs Python sets ...")
    oracle = run_oracle()
    print(f"  {oracle['operations_checked']:,} operations checked, "
          f"{oracle['mismatches']} mismatches")

    print("Running benchmarks (synthetic workloads) ...")
    results = run_benchmarks()
    for r in results:
        lat = r["latency_ms_median"]
        print(f"  {r['name']:>16}: n={r['cardinality_a']:>8,}  "
              f"roaring={r['sizes_bytes']['roaring']:>9,} B  "
              f"({r['bits_per_element_roaring']} bits/elem)  "
              f"AND roaring={lat['and_roaring']:.3f} ms  "
              f"set={lat['and_set']:.3f} ms  "
              f"naive={lat['and_naive_int']:.3f} ms")

    payload = {
        "synthetic_workloads": True,
        "note": "All workloads are seeded synthetic data; sizes/latencies "
                "are real measurements from this run.",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "oracle": oracle,
        "benchmarks": results,
        "runtime_seconds": round(time.time() - start, 2),
    }
    results_dir = os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    _plots(results, os.path.join(ROOT, "docs", "images"))
    print(f"Wrote results/results.json and 3 plots in "
          f"{payload['runtime_seconds']}s")
    return payload


if __name__ == "__main__":
    main()
