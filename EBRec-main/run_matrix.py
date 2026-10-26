#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the experiment matrix sequentially, skipping already-finished runs.

Usage:
    python run_matrix.py -d Youshu                       # all 19 scenarios, seeds 2022,1,42
    python run_matrix.py -d NetEase --runs S0,C-CL,S2-LGN,S3-CL:ES3 --seeds 2022
    python run_matrix.py -d iFashion --dry-run           # print the plan only

A run is skipped when logs/<dataset>/<scenario_tag>/seed<n>/test_metrics.json
already exists and looks complete (non-ES: >= --min-valid-epochs timed epochs,
ES: stopped at epoch >= 5). Use --force to rerun everything.
"""

import argparse
import json
import os
import subprocess
import sys
import time

FULL_MATRIX = [
    ("S0", "none"),
    ("S1", "ES1"), ("S1", "ES2"), ("S1", "ES3"),
    ("S2-CL", "none"), ("S2-LGN", "none"), ("S2-GNN", "none"),
    ("S3-CL", "ES1"), ("S3-CL", "ES2"), ("S3-CL", "ES3"),
    ("S3-LGN", "ES1"), ("S3-LGN", "ES2"), ("S3-LGN", "ES3"),
    ("S3-GNN", "ES1"), ("S3-GNN", "ES2"), ("S3-GNN", "ES3"),
    ("C-CL", "none"), ("C-LGN", "none"), ("C-GNN", "none"),
]
ES_SCENARIOS = ("S1", "S3-CL", "S3-LGN", "S3-GNN")
DEFAULT_SEEDS = (2022, 1, 42)
PROGRESS_FILE = "matrix_progress.json"


def get_cmd():
    p = argparse.ArgumentParser()
    p.add_argument("-d", "--dataset", required=True)
    p.add_argument("--runs", default="all",
                   help='comma list like "S0,C-CL,S2-LGN,S3-CL:ES3" or "all"')
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--min-valid-epochs", type=int, default=10)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def scenario_tag(scenario, es):
    return scenario if es == "none" else "%s-%s" % (scenario, es)


def parse_runs(spec):
    if spec.strip() == "all":
        return list(FULL_MATRIX)
    runs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            scenario, es = item.split(":", 1)
            scenario, es = scenario.strip(), es.strip()
            if es not in ("ES1", "ES2", "ES3"):
                raise SystemExit("bad es type %r in %r" % (es, item))
        else:
            scenario, es = item, "none"
        if scenario not in dict((s, e) for s, e in FULL_MATRIX):
            raise SystemExit("unknown scenario %r" % scenario)
        if scenario in ES_SCENARIOS and es == "none":
            raise SystemExit("%s needs an :ES1/:ES2/:ES3 suffix" % scenario)
        if scenario not in ES_SCENARIOS and es != "none":
            raise SystemExit("%s does not support early stopping" % scenario)
        runs.append((scenario, es))
    return runs


def run_is_valid(metrics_path, es, min_valid_epochs):
    if not os.path.isfile(metrics_path):
        return False
    try:
        data = json.load(open(metrics_path, encoding="utf-8"))
    except (ValueError, OSError):
        return False
    stop = data.get("stop_epoch")
    if es != "none":
        return isinstance(stop, int) and stop >= 5
    timed = (data.get("efficiency") or {}).get("epochs_timed", 0) or 0
    return timed >= min_valid_epochs


def teacher_cache_path(dataset):
    return os.path.join("savamodel", dataset, "teacher_cache.pt")


def find_s0_checkpoint(dataset):
    for seed in DEFAULT_SEEDS:
        path = os.path.join("checkpoints", dataset, "EBRec", "model", "S0_seed%d" % seed)
        if os.path.isfile(path):
            return path
    root = os.path.join("checkpoints", dataset, "EBRec", "model")
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            if name.startswith("S0_seed"):
                return os.path.join(root, name)
    return None


def run_one(dataset, scenario, es, seed, force, min_valid_epochs):
    tag = scenario_tag(scenario, es)
    run_dir = os.path.join("logs", dataset, tag, "seed%d" % seed)
    metrics_path = os.path.join(run_dir, "test_metrics.json")
    if not force and run_is_valid(metrics_path, es, min_valid_epochs):
        return "skipped", 0.0
    if not force and scenario in ("S2-CL", "S2-LGN", "S2-GNN",
                                  "S3-CL", "S3-LGN", "S3-GNN"):
        if not os.path.isfile(teacher_cache_path(dataset)):
            ckpt = find_s0_checkpoint(dataset)
            if ckpt is None:
                return "failed", 0.0
            os.makedirs(os.path.dirname(teacher_cache_path(dataset)), exist_ok=True)
            cmd = [sys.executable, "cache_teacher.py", "-d", dataset, "-c", ckpt]
            print("  building teacher cache:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
    cmd = [sys.executable, "train.py", "-d", dataset, "--scenario", scenario,
           "--seed", str(seed), "--es", es]
    os.makedirs(run_dir, exist_ok=True)
    console = os.path.join(run_dir, "console.log")
    print("  running:", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(console, "w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    return ("done" if rc == 0 else "failed"), dt


def save_progress(dataset, entries):
    payload = {"dataset": dataset, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "runs": entries}
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main():
    paras = get_cmd()
    runs = parse_runs(paras.runs)
    seeds = [int(s) for s in paras.seeds.split(",") if s.strip()]
    plan = [(sc, es, seed) for seed in seeds for sc, es in runs]

    print("dataset: %s | runs: %d unique | seeds: %s | total: %d"
          % (paras.dataset, len(runs), seeds, len(plan)), flush=True)
    if paras.dry_run:
        for sc, es, seed in plan:
            print("  ", scenario_tag(sc, es), "seed", seed, flush=True)
        return

    entries = []
    n_done = n_skip = n_fail = 0
    for i, (sc, es, seed) in enumerate(plan, 1):
        tag = scenario_tag(sc, es)
        print("[%d/%d] %s seed %d ..." % (i, len(plan), tag, seed), flush=True)
        status, dt = run_one(paras.dataset, sc, es, seed,
                             paras.force, paras.min_valid_epochs)
        entries.append({"run": tag, "seed": seed, "status": status,
                        "seconds": round(dt, 1)})
        if status == "done":
            n_done += 1
        elif status == "skipped":
            n_skip += 1
        else:
            n_fail += 1
        print("  %s (%.0f s) | done=%d skipped=%d failed=%d"
              % (status, dt, n_done, n_skip, n_fail), flush=True)
        save_progress(paras.dataset, entries)

    print("finished: done=%d skipped=%d failed=%d" % (n_done, n_skip, n_fail), flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
