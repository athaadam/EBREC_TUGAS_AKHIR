#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export the frozen teacher representations to a cache file.

Loads a trained EBRec checkpoint, freezes it, runs the clean (no dropout)
propagation once and stores the final user/bundle representations of both views
(item-level and bundle-level) so that every student scenario reads the exact
same cached knowledge (PRD section 11).

Usage:
    python cache_teacher.py -d Youshu -c checkpoints/Youshu/EBRec/model/<ckpt>
    python cache_teacher.py -d Youshu            # auto-discover newest checkpoint
"""

import os
import argparse

import torch
import yaml

from utility import Datasets
from models.EBRec import EBRec

VIEW_KEYS = ("IL_users", "BL_users", "IL_bundles", "BL_bundles")


def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0", type=str)
    parser.add_argument("-d", "--dataset", default="Youshu", type=str)
    parser.add_argument("-c", "--ckpt", default=None, type=str,
                        help="path to the teacher state_dict; if omitted, the newest checkpoint is used")
    parser.add_argument("-o", "--out", default=None, type=str,
                        help="output path (default: savamodel/<dataset>/teacher_cache.pt)")
    return parser.parse_args()


def find_latest_checkpoint(dataset):
    root = os.path.join("checkpoints", dataset, "EBRec", "model")
    candidates = []
    if os.path.isdir(root):
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                if not name.startswith("student_") and not name.endswith(".json"):
                    path = os.path.join(dirpath, name)
                    candidates.append(path)
    if not candidates:
        raise FileNotFoundError("No teacher checkpoint found under %s" % (root))
    return max(candidates, key=os.path.getmtime)


def load_teacher_cache(path, device="cpu"):
    cache = torch.load(path, map_location=device, weights_only=True)
    return {k: cache[k] for k in VIEW_KEYS}


def main():
    paras = get_cmd()
    conf_raw = yaml.safe_load(open("./config.yaml"))
    base = paras.dataset.split("_")[0]
    conf = dict(conf_raw[base])
    conf["dataset"] = paras.dataset
    conf["gpu"] = paras.gpu
    # flatten the search lists into single values (best settings of config.yaml)
    conf["embedding_size"] = conf["embedding_sizes"][0]
    conf["num_layers"] = conf["num_layerss"][0]
    conf["item_level_ratio"] = conf["item_level_ratios"][0]
    conf["bundle_level_ratio"] = conf["bundle_level_ratios"][0]
    conf["bundle_agg_ratio"] = conf["bundle_agg_ratios"][0]
    conf["c_lambda"] = conf["c_lambdas"][0]
    conf["c_temp"] = conf["c_temps"][0]
    conf["l2_reg"] = conf["l2_regs"][0]

    dataset = Datasets(conf)
    conf["num_users"] = dataset.num_users
    conf["num_bundles"] = dataset.num_bundles
    conf["num_items"] = dataset.num_items

    device = torch.device("cuda:" + paras.gpu if torch.cuda.is_available() else "cpu")
    conf["device"] = device

    ckpt_path = paras.ckpt or find_latest_checkpoint(paras.dataset)
    print("Loading teacher checkpoint:", ckpt_path)

    model = EBRec(conf, dataset.graphs).to(device)
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        users_feature, bundles_feature = model.propagate(test=True)

    out_path = paras.out or os.path.join("savamodel", paras.dataset, "teacher_cache.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    payload = {
        "IL_users": users_feature[0].detach().cpu(),
        "BL_users": users_feature[1].detach().cpu(),
        "IL_bundles": bundles_feature[0].detach().cpu(),
        "BL_bundles": bundles_feature[1].detach().cpu(),
        "num_users": int(conf["num_users"]),
        "num_bundles": int(conf["num_bundles"]),
        "num_items": int(conf["num_items"]),
        "embedding_size": int(conf["embedding_size"]),
        "dataset": paras.dataset,
        "source_checkpoint": ckpt_path,
    }
    torch.save(payload, out_path)
    print("Teacher cache saved to:", out_path)
    print("user rep:", tuple(payload["IL_users"].shape), "bundle rep:", tuple(payload["IL_bundles"].shape))


if __name__ == "__main__":
    main()
