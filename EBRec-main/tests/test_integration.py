#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end pipeline on a tiny synthetic dataset (PRD section 26 DoD).

Covers: teacher -> cache -> student with KD + ES3 + profiler + metrics,
without touching the real datasets (fast, CPU only).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim

from early_stopping import EarlyStopping
from models.DistillLoss import DistillLoss
from models.EBRec import EBRec
from models.StudentCL import StudentCL
from models.StudentGNN import StudentGNN
from models.StudentLightGCN import StudentLightGCN
from profiler import Profiler
from train import get_metrics

STUDENT_VARIANTS = {
    "lightgcn": StudentLightGCN,
    "cl": StudentCL,
    "gnn": StudentGNN,
}


def _make_batch(n=6, num_bundles=8, neg=1):
    users = torch.arange(n).unsqueeze(1)
    pos = torch.arange(n).unsqueeze(1) % num_bundles
    negs = torch.randint(0, num_bundles, (n, neg))
    return [users, torch.cat([pos, negs], dim=1)]


def _teacher_cache_from_model(model):
    model.eval()
    with torch.no_grad():
        uf, bf = model.propagate(test=True)
    return {
        "IL_users": uf[0].detach(),
        "BL_users": uf[1].detach(),
        "IL_bundles": bf[0].detach(),
        "BL_bundles": bf[1].detach(),
    }


def _mini_train(student, teacher_cache, teacher_conf, batches, epochs=3, es_type="none"):
    """Mirror of the KD training loop of train.run_scenario on tiny batches.

    ``teacher_conf`` must keep the teacher embedding size: DistillLoss builds
    its projection from d_S (student_embedding_size) up to d_T (embedding_size).
    """
    distiller = DistillLoss(teacher_conf)
    params = list(student.parameters()) + list(distiller.parameters())
    optimizer = optim.Adam(params, lr=0.01, weight_decay=teacher_conf["l2_reg"])
    es = EarlyStopping(teacher_conf, es_type=es_type)
    profiler = Profiler("cpu")

    for epoch in range(epochs):
        student.train(True)
        profiler.start_train()
        loss_sum = 0.0
        for batch in batches:
            optimizer.zero_grad()
            bpr_loss, c_loss, users_emb, bundles_emb = student(batch, ED_drop=False)
            loss = bpr_loss
            if c_loss is not None:
                loss = loss + teacher_conf["c_lambda"] * c_loss
            users, bundles = batch
            t_users = [
                teacher_cache["IL_users"][users.squeeze(1)],
                teacher_cache["BL_users"][users.squeeze(1)],
            ]
            t_bundles = [
                teacher_cache["IL_bundles"][bundles[:, 0]],
                teacher_cache["BL_bundles"][bundles[:, 0]],
            ]
            s_users = [u[:, 0, :] for u in users_emb]
            s_bundles = [b[:, 0, :] for b in bundles_emb]
            feat_loss, rel_loss, kd_loss = distiller(
                s_users, s_bundles, t_users, t_bundles
            )
            total = loss + kd_loss
            total.backward()
            optimizer.step()
            loss_sum += total.item()
        profiler.end_train()
        profiler.next_epoch()

        stop, _ = es.step(epoch, loss_sum, loss_sum, metric=0.5 - 0.01 * epoch)
        if stop:
            return es, profiler, epoch
    return es, profiler, epochs - 1


def _kd_conf(conf, d_s):
    """Teacher conf with the KD keys DistillLoss needs (d_T stays teacher's)."""
    c = dict(conf)
    c["student_embedding_size"] = d_s
    c["kd_use_feat"] = True
    c["kd_use_rel"] = True
    c["kd_m"] = 4
    return c


def test_teacher_then_student_kd_pipeline(conf, graphs):
    """Teacher -> cache -> student KD train loop runs to completion."""
    teacher = EBRec(conf, graphs)
    cache = _teacher_cache_from_model(teacher)

    kd_conf = _kd_conf(conf, d_s=8)
    student_conf = dict(conf)
    student_conf["embedding_size"] = 8
    student_conf["num_layers"] = 1

    batches = [_make_batch() for _ in range(3)]
    student = STUDENT_VARIANTS["lightgcn"](student_conf, graphs)
    es, profiler, last_epoch = _mini_train(
        student, cache, kd_conf, batches, epochs=3
    )
    assert last_epoch == 2
    assert profiler.summary()["epochs_timed"] == 2  # epoch 0 warm-up excluded


def test_all_student_variants_complete_one_epoch(conf, graphs):
    """All three student variants must train, including KD, in one epoch."""
    teacher = EBRec(conf, graphs)
    cache = _teacher_cache_from_model(teacher)

    kd_conf = _kd_conf(conf, d_s=8)
    student_conf = dict(conf)
    student_conf["embedding_size"] = 8
    student_conf["num_layers"] = 1
    batches = [_make_batch() for _ in range(2)]

    for name, cls in STUDENT_VARIANTS.items():
        student = cls(student_conf, graphs)
        es, profiler, last = _mini_train(student, cache, kd_conf, batches, epochs=1)
        assert last == 0, "%s failed to complete one epoch" % name
        assert Profiler.count_params(student) > 0


def test_es3_stops_early_in_pipeline(conf, graphs):
    """With a flat metric ES3 must stop before Emax inside the loop."""
    teacher = EBRec(conf, graphs)
    cache = _teacher_cache_from_model(teacher)
    kd_conf = _kd_conf(conf, d_s=8)
    kd_conf.update({"es_patience": 2, "es_delta": 0.0, "epochs": 50})

    student_conf = dict(conf)
    student_conf["embedding_size"] = 8
    student_conf["num_layers"] = 1

    student = StudentLightGCN(student_conf, graphs)
    batches = [_make_batch() for _ in range(1)]
    es, _, last = _mini_train(
        student, cache, kd_conf, batches, epochs=50, es_type="ES3"
    )
    assert es.best_epoch is not None
    assert es.stop_epoch == es.best_epoch + 2 or es.stop_epoch == 2


def test_metrics_computed_on_synthetic_predictions():
    """get_metrics must work end-to-end with synthetic scores."""
    pred = torch.zeros(4, 40)
    grd = torch.zeros(4, 40)
    grd[torch.arange(4), 0] = 1.0
    pred[torch.arange(4), 0] = 5.0
    pred[torch.arange(4), 1:] = torch.linspace(4.0, 0.0, 39)

    metrics = {"recall": {20: [0, 0], 40: [0, 0]}, "ndcg": {20: [0, 0], 40: [0, 0]}}
    metrics = get_metrics(metrics, grd, pred, [20, 40])
    for k in (20, 40):
        assert abs(metrics["recall"][k][0] / metrics["recall"][k][1] - 1.0) < 1e-6
        assert abs(metrics["ndcg"][k][0] / metrics["ndcg"][k][1] - 1.0) < 1e-6


def test_student_checkpoint_save_reload_roundtrip(conf, graphs, tmp_path):
    """The saved student state_dict must reload into a fresh model."""
    student = StudentLightGCN(conf, graphs)
    path = str(tmp_path / "student.pt")
    torch.save(student.state_dict(), path)

    reloaded = StudentLightGCN(conf, graphs)
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    for (n1, p1), (n2, p2) in zip(
        student.named_parameters(), reloaded.named_parameters()
    ):
        assert n1 == n2
        assert torch.equal(p1, p2)
