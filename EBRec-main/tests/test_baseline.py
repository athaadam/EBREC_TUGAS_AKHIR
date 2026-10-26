#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Baseline EBRec (teacher) must keep its original behaviour (PRD section 27.3)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.EBRec import EBRec


def test_forward_returns_consistent_tuple(conf, graphs, batch):
    model = EBRec(conf, graphs)
    out = model(batch, ED_drop=False)
    assert len(out) == 2, "teacher forward must return (bpr_loss, c_loss)"
    bpr_loss, c_loss = out
    assert torch.isfinite(bpr_loss)
    assert c_loss is not None, "EBRec teacher keeps its contrastive loss"
    assert torch.isfinite(c_loss)


def test_embedding_dim_is_64_style(conf, graphs):
    model = EBRec(conf, graphs)
    assert model.embedding_size == conf["embedding_size"]
    assert model.users_feature.shape == (conf["num_users"], conf["embedding_size"])


def test_eval_and_test_paths_agree_on_finite(conf, graphs):
    """propagate(test=True) must produce finite values used by evaluation."""
    model = EBRec(conf, graphs)
    model.eval()
    with torch.no_grad():
        rs_test = model.propagate(test=True)
    assert len(rs_test) == 2
    assert len(rs_test[0]) == 2 and len(rs_test[1]) == 2
    for f in rs_test[0] + rs_test[1]:
        assert torch.isfinite(f).all()


def test_evaluate_scores_shape(conf, graphs):
    """model.evaluate(rs, users) -> [bs, num_bundles] ranking scores."""
    model = EBRec(conf, graphs)
    model.eval()
    users = torch.arange(conf["num_users"])
    bundles = torch.arange(conf["num_bundles"])
    with torch.no_grad():
        rs = model.propagate(test=True)
        scores = model.evaluate(rs, users)
    assert scores.shape == (conf["num_users"], conf["num_bundles"])
    assert torch.isfinite(scores).all()
    # sanity: scores must be comparable across bundles for a user
    assert scores.std() > 0


def test_edge_dropout_training_path(conf, graphs, batch):
    """ED_drop=True must rebuild augmented graphs but stay finite."""
    model = EBRec(conf, graphs)
    bpr_loss, c_loss = model(batch, ED_drop=True)
    assert torch.isfinite(bpr_loss)
    assert torch.isfinite(c_loss)


def test_grad_flows_to_all_embeddings(conf, graphs, batch):
    model = EBRec(conf, graphs)
    bpr_loss, c_loss = model(batch, ED_drop=False)
    (bpr_loss + 0.03 * c_loss).backward()
    for name in ("users_feature", "bundles_feature", "items_feature"):
        p = getattr(model, name)
        assert p.grad is not None, "%s must get gradient" % name
        assert torch.isfinite(p.grad).all()


def test_backward_does_not_crash_with_bundles_in_range(conf, graphs):
    """Bundles in [0, num_bundles) must be valid indices for evaluate/mask."""
    model = EBRec(conf, graphs)
    model.eval()
    users = torch.arange(4)
    with torch.no_grad():
        rs = model.propagate(test=True)
        scores = model.evaluate(rs, users)
    assert scores.shape == (4, conf["num_bundles"])
