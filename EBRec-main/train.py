#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EBRec training entry point with Knowledge Distillation and Early Stopping.

Scenarios (PRD section 17):
    S0      EBRec baseline (teacher), full 100 epochs
    S1      EBRec baseline + early stopping
    S2-*    student + KD (no early stopping)
    S3-*    student + KD + early stopping
    C-*     student without KD (control, to prove the gain comes from KD)
where * is CL, LGN (LightGCN) or GNN.

Examples:
    python train.py -d Youshu                          # baseline S0 (teacher)
    python train.py -d Youshu --scenario S1 --es ES3   # baseline + ES3
    python train.py -d Youshu --scenario S3-LGN --es ES1 --seed 2
"""

import os
import csv
import json
import yaml
import random
import argparse
import numpy as np
from tqdm import tqdm
from itertools import product

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from utility import Datasets
from models.EBRec import EBRec, cal_bpr_loss
from models.StudentLightGCN import StudentLightGCN
from models.StudentCL import StudentCL
from models.StudentGNN import StudentGNN
from models.DistillLoss import DistillLoss
from early_stopping import EarlyStopping
from profiler import Profiler

STUDENT_CLASSES = {"lightgcn": StudentLightGCN, "cl": StudentCL, "gnn": StudentGNN}

SCENARIOS = {
    "S0":     {"model": "teacher", "kd": False, "es": False, "variant": None},
    "S1":     {"model": "teacher", "kd": False, "es": True,  "variant": None},
    "S2-CL":  {"model": "student", "kd": True,  "es": False, "variant": "cl"},
    "S2-LGN": {"model": "student", "kd": True,  "es": False, "variant": "lightgcn"},
    "S2-GNN": {"model": "student", "kd": True,  "es": False, "variant": "gnn"},
    "S3-CL":  {"model": "student", "kd": True,  "es": True,  "variant": "cl"},
    "S3-LGN": {"model": "student", "kd": True,  "es": True,  "variant": "lightgcn"},
    "S3-GNN": {"model": "student", "kd": True,  "es": True,  "variant": "gnn"},
    "C-CL":   {"model": "student", "kd": False, "es": False, "variant": "cl"},
    "C-LGN":  {"model": "student", "kd": False, "es": False, "variant": "lightgcn"},
    "C-GNN":  {"model": "student", "kd": False, "es": False, "variant": "gnn"},
}

CSV_HEADER = ["epoch", "train_loss", "bpr_loss", "cl_loss", "feat_loss", "rel_loss",
              "val_loss", "r", "r_rep",
              "val_recall20", "val_ndcg20", "val_recall40", "val_ndcg40",
              "test_recall20", "test_ndcg20", "test_recall40", "test_ndcg40",
              "train_time_s", "eval_time_s", "peak_mem_gb", "is_best"]

TEACHER_VIEW_KEYS = ("IL_users", "BL_users", "IL_bundles", "BL_bundles")


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0", type=str, help="which gpu to use")
    parser.add_argument("-d", "--dataset", default="Youshu", type=str,
                        help="which dataset to use, options: NetEase, Youshu, iFashion")
    parser.add_argument("-m", "--model", default="EBRec", type=str, help="which model to use, options: EBRec")
    parser.add_argument("-i", "--info", default="", type=str, help="auxiliary info appended to the run name")
    parser.add_argument("--scenario", default="S0", type=str, choices=sorted(SCENARIOS.keys()))
    parser.add_argument("--es", default=None, type=str, choices=["none", "ES1", "ES2", "ES3"],
                        help="early stopping type (only used by S1/S3 scenarios)")
    parser.add_argument("--seed", default=2022, type=int)
    parser.add_argument("--epochs", default=None, type=int, help="override Emax")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config key for ablation/sensitivity runs, e.g. --set kd_beta=0.5")
    return parser.parse_args()


def apply_overrides(conf, overrides):
    """Apply KEY=VALUE overrides, casting each value to the type of the existing config entry."""
    for item in overrides:
        key, _, raw = item.partition("=")
        if key not in conf:
            raise KeyError("unknown config key: %s" % key)
        current = conf[key]
        if isinstance(current, bool):
            value = raw.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            value = int(raw)
        elif isinstance(current, float):
            value = float(raw)
        else:
            value = raw
        conf[key] = value
    return conf


def get_dataset_conf(conf_raw, dataset_name):
    base = dataset_name.split("_")[0]
    conf = dict(conf_raw[base])
    for key in ("runtime", "student", "kd", "early_stopping"):
        if key in conf_raw and conf_raw[key]:
            conf.update(conf_raw[key])
    return conf


def build_model(conf, graphs, scenario_conf):
    if scenario_conf["model"] == "teacher":
        return EBRec(conf, graphs), conf

    student_conf = dict(conf)
    student_conf["embedding_size"] = int(conf["student_embedding_size"])
    student_conf["num_layers"] = int(conf["student_num_layers"])
    cls = STUDENT_CLASSES[scenario_conf["variant"]]
    return cls(student_conf, graphs), student_conf


def load_teacher_cache(path, device):
    cache = torch.load(path, map_location=device, weights_only=True)
    return {k: cache[k] for k in TEACHER_VIEW_KEYS}


def get_metrics(metrics, grd, pred, topks):
    grd = grd.to(pred.device)
    tmp = {"recall": {}, "ndcg": {}}
    for topk in topks:
        _, col_indice = torch.topk(pred, topk)
        row_indice = torch.zeros_like(col_indice) + torch.arange(pred.shape[0], device=pred.device, dtype=torch.long).view(-1, 1)
        is_hit = grd[row_indice.view(-1), col_indice.view(-1)].view(-1, topk)

        tmp["recall"][topk] = get_recall(pred, grd, is_hit, topk)
        tmp["ndcg"][topk] = get_ndcg(pred, grd, is_hit, topk)

    for m, topk_res in tmp.items():
        for topk, res in topk_res.items():
            for i, x in enumerate(res):
                metrics[m][topk][i] += x

    return metrics


def get_recall(pred, grd, is_hit, topk):
    epsilon = 1e-8
    hit_cnt = is_hit.sum(dim=1)
    num_pos = grd.sum(dim=1)

    denorm = pred.shape[0] - (num_pos == 0).sum().item()
    nomina = (hit_cnt / (num_pos + epsilon)).sum().item()

    return [nomina, denorm]


def get_ndcg(pred, grd, is_hit, topk):
    def DCG(hit, topk, device):
        hit = hit / torch.log2(torch.arange(2, topk + 2, device=device, dtype=torch.float))
        return hit.sum(-1)

    def IDCG(num_pos, topk, device):
        hit = torch.zeros(topk, dtype=torch.float, device=device)
        hit[:num_pos] = 1
        return DCG(hit, topk, device)

    device = grd.device
    IDCGs = torch.empty(1 + topk, dtype=torch.float, device=device)
    IDCGs[0] = 1
    for i in range(1, topk + 1):
        IDCGs[i] = IDCG(i, topk, device)

    num_pos = grd.sum(dim=1).clamp(0, topk).to(torch.long)
    dcg = DCG(is_hit, topk, device)

    idcg = IDCGs[num_pos]
    ndcg = dcg / idcg.to(device)

    denorm = pred.shape[0] - (num_pos == 0).sum().item()
    nomina = ndcg.sum().item()

    return [nomina, denorm]


def test(model, dataloader, conf, rs=None):
    tmp_metrics = {}
    for m in ["recall", "ndcg"]:
        tmp_metrics[m] = {}
        for topk in conf["topk"]:
            tmp_metrics[m][topk] = [0, 0]

    device = conf["device"]
    model.eval()
    if rs is None:
        with torch.no_grad():
            rs = model.propagate(test=True)
    with torch.no_grad():
        for users, ground_truth_u_b, train_mask_u_b in dataloader:
            pred_b = model.evaluate(rs, users.to(device))
            pred_b -= 1e8 * train_mask_u_b.to(device)
            tmp_metrics = get_metrics(tmp_metrics, ground_truth_u_b, pred_b, conf["topk"])

    metrics = {}
    for m, topk_res in tmp_metrics.items():
        metrics[m] = {}
        for topk, res in topk_res.items():
            metrics[m][topk] = res[0] / res[1]

    return metrics


def val_loss_from_rs(model, rs, dataloader, conf):
    device = conf["device"]
    total, nb = 0.0, 0
    with torch.no_grad():
        for users, bundles in dataloader:
            users, bundles = users.to(device), bundles.to(device)
            users_emb = [i[users].expand(-1, bundles.shape[1], -1) for i in rs[0]]
            bundles_emb = [i[bundles] for i in rs[1]]
            pred = torch.sum(users_emb[0] * bundles_emb[0], 2) + torch.sum(users_emb[1] * bundles_emb[1], 2)
            total += float(cal_bpr_loss(pred))
            nb += 1
    return total / max(nb, 1)


def evaluate(model, dataset, conf):
    model.eval()
    with torch.no_grad():
        rs = model.propagate(test=True)
        val_metrics = test(model, dataset.val_loader, conf, rs=rs)
        test_metrics = test(model, dataset.test_loader, conf, rs=rs)
        val_loss = val_loss_from_rs(model, rs, dataset.val_loss_loader, conf)
    bundle_rep = torch.cat([rs[1][0].detach(), rs[1][1].detach()], dim=1)
    return {"val": val_metrics, "test": test_metrics}, val_loss, bundle_rep


def checkpoint_path(conf, scenario_tag, dataset_name, seed):
    if conf["scenario"] in ("S0", "S1"):
        return os.path.join("checkpoints", dataset_name, "EBRec", "model",
                            "%s_seed%d" % (scenario_tag, seed))
    return os.path.join("savamodel", dataset_name,
                        "student_%s_%s_seed%d.pt" % (conf["student_variant"], scenario_tag, seed))


def main():
    conf_raw = yaml.safe_load(open("./config.yaml"))
    paras = get_cmd().__dict__
    dataset_name = paras["dataset"]
    assert paras["model"] in ["EBRec"], "Pls select models from: EBRec"

    scenario = paras["scenario"]
    sc = SCENARIOS[scenario]

    conf = get_dataset_conf(conf_raw, dataset_name)
    conf["dataset"] = dataset_name
    conf["model"] = paras["model"]
    conf["gpu"] = paras["gpu"]
    conf["info"] = paras["info"]
    conf["scenario"] = scenario
    conf["seed"] = paras["seed"]
    if sc["variant"] is not None:
        conf["student_variant"] = sc["variant"]
    if not sc["es"]:
        conf["es_type"] = "none"
    elif paras["es"] is not None:
        conf["es_type"] = paras["es"]
    if paras["epochs"] is not None:
        conf["epochs"] = paras["epochs"]
    apply_overrides(conf, paras["set"])

    set_seed(conf["seed"])

    dataset = Datasets(conf)
    conf["num_users"] = dataset.num_users
    conf["num_bundles"] = dataset.num_bundles
    conf["num_items"] = dataset.num_items

    device = torch.device("cuda:" + conf["gpu"] if torch.cuda.is_available() else "cpu")
    conf["device"] = device
    print(conf)

    results = []
    for lr, l2_reg, item_level_ratio, bundle_level_ratio, bundle_agg_ratio, embedding_size, num_layers, c_lambda, c_temp in \
            product(conf['lrs'], conf['l2_regs'], conf['item_level_ratios'], conf['bundle_level_ratios'],
                    conf['bundle_agg_ratios'], conf["embedding_sizes"], conf["num_layerss"],
                    conf["c_lambdas"], conf["c_temps"]):
        conf["l2_reg"] = l2_reg
        conf["embedding_size"] = embedding_size
        conf["item_level_ratio"] = item_level_ratio
        conf["bundle_level_ratio"] = bundle_level_ratio
        conf["bundle_agg_ratio"] = bundle_agg_ratio
        conf["num_layers"] = num_layers
        conf["c_lambda"] = c_lambda
        conf["c_temp"] = c_temp
        results.append(run_scenario(conf, dataset, sc, lr))

    return results


def run_scenario(conf, dataset, sc, lr):
    device = conf["device"]
    dataset_name = conf["dataset"]
    scenario = conf["scenario"]
    seed = conf["seed"]

    scenario_tag = scenario if conf["es_type"] == "none" else "%s-%s" % (scenario, conf["es_type"])
    if conf.get("info"):
        scenario_tag = "%s-%s" % (scenario_tag, conf["info"])

    run_dir = os.path.join("logs", dataset_name, scenario_tag, "seed%d" % seed)
    tb_dir = os.path.join("runs", dataset_name, scenario_tag, "seed%d" % seed)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

    ckpt_path = checkpoint_path(conf, scenario_tag, dataset_name, seed)
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    model, model_conf = build_model(conf, dataset.graphs, sc)
    model.to(device)

    distiller = None
    teacher_cache = None
    if sc["kd"]:
        cache_path = conf.get("teacher_cache") or os.path.join("savamodel", dataset_name, "teacher_cache.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                "Teacher cache not found at %s. Run cache_teacher.py first." % (cache_path))
        teacher_cache = load_teacher_cache(cache_path, device)
        distiller = DistillLoss(conf).to(device)

    params = list(model.parameters()) + (list(distiller.parameters()) if distiller else [])
    optimizer = optim.Adam(params, lr=lr, weight_decay=conf["l2_reg"])

    es = EarlyStopping(conf, es_type=conf["es_type"])
    profiler = Profiler(device)
    writer = SummaryWriter(tb_dir)

    dump_conf = {k: v for k, v in conf.items() if k != "device"}
    json.dump(dump_conf, open(os.path.join(run_dir, "config.json"), "w"), indent=2, default=str)

    csv_file = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(CSV_HEADER)

    batch_cnt = len(dataset.train_loader)
    ed_interval_bs = max(1, int(batch_cnt * conf["ed_interval"]))

    num_params = Profiler.count_params(model)
    best = {"metric": -np.inf, "epoch": -1, "val": None, "test": None}
    stop_epoch = None

    uses_cl = getattr(model, "uses_contrastive", False)
    lambda_cl = conf.get("student_lambda_cl")
    if lambda_cl is None:
        lambda_cl = conf["c_lambda"]

    emax = conf["epochs"]
    for epoch in range(emax):
        model.train(True)
        profiler.start_train()
        epoch_anchor = epoch * batch_cnt
        loss_acc = bpr_acc = cl_acc = feat_acc = rel_acc = 0.0
        nb = 0
        pbar = tqdm(enumerate(dataset.train_loader), total=batch_cnt)
        for batch_i, batch in pbar:
            optimizer.zero_grad()
            batch = [x.to(device) for x in batch]
            batch_anchor = epoch_anchor + batch_i
            ED_drop = conf["aug_type"] == "ED" and (batch_anchor + 1) % ed_interval_bs == 0

            users_emb = bundles_emb = None
            if sc["model"] == "teacher":
                bpr_loss, c_loss = model(batch, ED_drop=ED_drop)
            else:
                bpr_loss, c_loss, users_emb, bundles_emb = model(batch, ED_drop=ED_drop)

            loss = bpr_loss
            if c_loss is not None:
                loss = loss + lambda_cl * c_loss

            feat_loss = rel_loss = None
            if distiller is not None:
                users, bundles = batch
                t_users = [teacher_cache["IL_users"][users.squeeze(1)],
                           teacher_cache["BL_users"][users.squeeze(1)]]
                t_bundles = [teacher_cache["IL_bundles"][bundles[:, 0]],
                             teacher_cache["BL_bundles"][bundles[:, 0]]]
                s_users = [u[:, 0, :] for u in users_emb]
                s_bundles = [b[:, 0, :] for b in bundles_emb]
                feat_loss, rel_loss, kd_loss = distiller(s_users, s_bundles, t_users, t_bundles)
                loss = loss + kd_loss

            loss.backward()
            optimizer.step()

            loss_acc += float(loss.detach())
            bpr_acc += float(bpr_loss.detach())
            if c_loss is not None:
                cl_acc += float(c_loss.detach())
            if feat_loss is not None:
                feat_acc += float(feat_loss.detach())
                rel_acc += float(rel_loss.detach())
            nb += 1
            pbar.set_description("epoch %d, loss: %.4f, bpr: %.4f" % (epoch, float(loss.detach()), float(bpr_loss.detach())))

        train_time = profiler.end_train()
        div = max(nb, 1)
        train_loss_avg = loss_acc / div

        profiler.start_eval()
        metrics, val_loss, bundle_rep = evaluate(model, dataset, conf)
        eval_time = profiler.end_eval()

        metric20 = metrics["val"]["ndcg"][20]
        stop, is_best = es.step(epoch, train_loss_avg, val_loss, metric20, bundle_rep)

        if is_best:
            best["metric"] = metric20
            best["epoch"] = epoch
            best["val"] = metrics["val"]
            best["test"] = metrics["test"]
            torch.save(model.state_dict(), ckpt_path)

        r = es.last_r if es.last_r is not None else ""
        r_rep = es.last_r_rep if es.last_r_rep is not None else ""
        csv_writer.writerow([
            epoch, train_loss_avg, bpr_acc / div, cl_acc / div, feat_acc / div, rel_acc / div,
            val_loss, r, r_rep,
            metrics["val"]["recall"][20], metrics["val"]["ndcg"][20],
            metrics["val"]["recall"][40], metrics["val"]["ndcg"][40],
            metrics["test"]["recall"][20], metrics["test"]["ndcg"][20],
            metrics["test"]["recall"][40], metrics["test"]["ndcg"][40],
            train_time, eval_time, profiler.peak_memory_gb(), int(is_best)])
        csv_file.flush()

        writer.add_scalar("loss/train", train_loss_avg, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("metric/val_ndcg20", metric20, epoch)
        writer.add_scalar("metric/val_recall20", metrics["val"]["recall"][20], epoch)
        writer.add_scalar("metric/test_ndcg20", metrics["test"]["ndcg"][20], epoch)
        writer.add_scalar("metric/test_recall20", metrics["test"]["recall"][20], epoch)
        if r != "":
            writer.add_scalar("early_stopping/r", r, epoch)
        if r_rep != "":
            writer.add_scalar("early_stopping/r_rep", r_rep, epoch)

        profiler.next_epoch()

        print("epoch %d | train %.4f | val %.4f | val_ndcg@20 %.5f | r %s | r_rep %s | best epoch %d"
              % (epoch, train_loss_avg, val_loss, metric20, r, r_rep, best["epoch"]))

        if stop:
            stop_epoch = epoch
            if epoch + 1 >= es.max_epochs:
                print("Reached max epochs (%d) at epoch %d" % (es.max_epochs, epoch))
            elif conf["es_type"] != "none":
                print("Early stopping triggered at epoch %d (es_type=%s)" % (epoch, conf["es_type"]))
            break

    csv_file.close()
    writer.close()

    result = {
        "scenario": scenario,
        "scenario_tag": scenario_tag,
        "dataset": dataset_name,
        "seed": seed,
        "es_type": conf["es_type"],
        "student_variant": sc["variant"],
        "kd": sc["kd"],
        "checkpoint": ckpt_path,
        "stop_epoch": stop_epoch,
        "best_epoch": best["epoch"],
        "best_val_ndcg20": best["metric"],
        "best_val": best["val"],
        "best_test": best["test"],
        "num_params": num_params,
        "efficiency": profiler.summary(),
    }
    json.dump(result, open(os.path.join(run_dir, "test_metrics.json"), "w"), indent=2, default=str)
    print(json.dumps(result, indent=2, default=str))

    return result


if __name__ == "__main__":
    main()
