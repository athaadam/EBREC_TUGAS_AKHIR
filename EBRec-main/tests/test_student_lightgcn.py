#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Student-LightGCN (PRD: no contrastive loss, linear propagation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.StudentLightGCN import StudentLightGCN


def test_forward_returns_four_items(student_conf, graphs, batch):
    model = StudentLightGCN(student_conf, graphs)
    bpr_loss, c_loss, users_emb, bundles_emb = model(batch, ED_drop=False)
    assert torch.isfinite(bpr_loss)
    assert c_loss is None, "LightGCN student must not compute contrastive loss"
    assert bpr_loss.requires_grad
    assert len(users_emb) == 2 and len(bundles_emb) == 2
    for u in users_emb:
        assert u.shape == (6, 2, student_conf["embedding_size"])
    for b in bundles_emb:
        assert b.shape == (6, 2, student_conf["embedding_size"])


def test_no_contrastive_flag(student_conf, graphs):
    model = StudentLightGCN(student_conf, graphs)
    assert model.uses_contrastive is False


def test_uses_linear_propagation(student_conf, graphs, batch):
    """Student-LightGCN must inherit EBRec.propagate, not a weighted GNN."""
    model = StudentLightGCN(student_conf, graphs)
    assert StudentLightGCN.propagate is model.__class__.__bases__[0].propagate
    assert not hasattr(model, "item_gnn")


def test_loss_backward(student_conf, graphs, batch):
    model = StudentLightGCN(student_conf, graphs)
    bpr_loss, _, _, _ = model(batch, ED_drop=False)
    bpr_loss.backward()
    assert model.users_feature.grad is not None
    assert torch.isfinite(model.users_feature.grad).all()


def test_embedding_dim_matches_config(student_conf, graphs):
    model = StudentLightGCN(student_conf, graphs)
    assert model.users_feature.shape == (
        student_conf["num_users"],
        student_conf["embedding_size"],
    )
    assert model.bundles_feature.shape == (
        student_conf["num_bundles"],
        student_conf["embedding_size"],
    )
    assert model.items_feature.shape == (
        student_conf["num_items"],
        student_conf["embedding_size"],
    )


def test_eval_forward_mode(student_conf, graphs):
    """propagate(test=True) must also produce finite representations."""
    model = StudentLightGCN(student_conf, graphs)
    model.eval()
    with torch.no_grad():
        users_feature, bundles_feature = model.propagate(test=True)
    assert users_feature[0].shape[1] == student_conf["embedding_size"]
    assert bundles_feature[0].shape[1] == student_conf["embedding_size"]
    assert torch.isfinite(users_feature[0]).all()
    assert torch.isfinite(bundles_feature[0]).all()
