#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from train import get_metrics, get_ndcg, get_recall


def _perfect_case(n=4, d=60):
    """Each user has exactly one relevant bundle, ranked first by pred."""
    pred = torch.zeros(n, d)
    grd = torch.zeros(n, d)
    grd[torch.arange(n), 0] = 1.0
    pred[torch.arange(n), 0] = 5.0
    pred[torch.arange(n), 1:] = torch.linspace(4.0, 0.0, d - 1)
    return pred, grd


def test_get_ndcg_perfect_ranking_is_one():
    pred, grd = _perfect_case()
    topk = 10
    _, col = torch.topk(pred, topk)
    rows = torch.arange(pred.shape[0]).view(-1, 1).expand_as(col)
    is_hit = grd[rows.reshape(-1), col.reshape(-1)].view(-1, topk)
    nomina, denorm = get_ndcg(pred, grd, is_hit, topk)
    assert denorm > 0
    assert abs(nomina / denorm - 1.0) < 1e-6


def test_get_ndcg_miss_is_zero():
    pred, grd = _perfect_case()
    topk = 10
    grd = torch.roll(grd, shifts=20, dims=1)  # positives now at index 20 (outside top-10)
    _, col = torch.topk(pred, topk)
    rows = torch.arange(pred.shape[0]).view(-1, 1).expand_as(col)
    is_hit = grd[rows.reshape(-1), col.reshape(-1)].view(-1, topk)
    nomina, denorm = get_ndcg(pred, grd, is_hit, topk)
    assert abs(nomina) < 1e-8


def test_get_recall_perfect_is_one():
    pred, grd = _perfect_case()
    topk = 10
    _, col = torch.topk(pred, topk)
    rows = torch.arange(pred.shape[0]).view(-1, 1).expand_as(col)
    is_hit = grd[rows.reshape(-1), col.reshape(-1)].view(-1, topk)
    nomina, denorm = get_recall(pred, grd, is_hit, topk)
    assert denorm == pred.shape[0]
    assert abs(nomina / denorm - 1.0) < 1e-6


def test_get_metrics_accumulates():
    pred, grd = _perfect_case()
    metrics = {}
    for m in ["recall", "ndcg"]:
        metrics[m] = {}
        for topk in [10, 20]:
            metrics[m][topk] = [0, 0]

    metrics = get_metrics(metrics, grd, pred, [10, 20])
    first = metrics["ndcg"][10][0]

    metrics = get_metrics(metrics, grd, pred, [10, 20])
    assert metrics["ndcg"][10][0] == 2 * first
    assert metrics["recall"][20][1] == 2 * pred.shape[0]

    final = metrics["recall"][10][0] / metrics["recall"][10][1]
    assert abs(final - 1.0) < 1e-6


def test_get_metrics_shape_independent_of_batch():
    pred, grd = _perfect_case(n=7, d=80)
    metrics = {}
    for m in ["recall", "ndcg"]:
        metrics[m] = {}
        for topk in [10, 20]:
            metrics[m][topk] = [0, 0]
    metrics = get_metrics(metrics, grd, pred, [10, 20])
    assert metrics["ndcg"][10][1] == 7
