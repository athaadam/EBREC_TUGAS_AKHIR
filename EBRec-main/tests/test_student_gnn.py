#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Student-GNN (PRD: weighted GNN propagation with nonlinear activation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.GNNLayer import GNNLayer, get_activation
from models.StudentGNN import StudentGNN
from models.StudentLightGCN import StudentLightGCN


def test_gnn_layer_output_shape():
    layer = GNNLayer(8, 8, "LeakyReLU")
    x = torch.randn(5, 8)
    y = layer(x)
    assert y.shape == (5, 8)


def test_gnn_layer_learnable_weight():
    layer = GNNLayer(8, 16, "ReLU")
    assert layer.linear.weight.shape == (16, 8)
    assert layer.linear.weight.requires_grad


def test_get_activation_variants():
    assert isinstance(get_activation("LeakyReLU"), torch.nn.LeakyReLU)
    assert isinstance(get_activation("ReLU"), torch.nn.ReLU)
    assert isinstance(get_activation("none"), torch.nn.Identity)
    assert isinstance(get_activation(None), torch.nn.Identity)
    try:
        get_activation("NotAnActivation")
        raised = False
    except ValueError:
        raised = True
    assert raised, "unknown activation must raise ValueError"


def test_student_gnn_creates_layers(student_conf, graphs):
    model = StudentGNN(student_conf, graphs)
    assert hasattr(model, "item_gnn") and hasattr(model, "bundle_gnn")
    assert len(model.item_gnn) == student_conf["num_layers"]
    assert len(model.bundle_gnn) == student_conf["num_layers"]
    # 2 blocks x (num_layers x [weight + bias])
    extra = sum(p.numel() for p in model.item_gnn.parameters()) + sum(
        p.numel() for p in model.bundle_gnn.parameters()
    )
    lg = StudentLightGCN(student_conf, graphs)
    base = sum(p.numel() for p in lg.parameters())
    assert sum(p.numel() for p in model.parameters()) == base + extra
    assert extra > 0, "GNN weights must add parameters over LightGCN"


def test_student_gnn_forward(student_conf, graphs, batch):
    model = StudentGNN(student_conf, graphs)
    bpr_loss, c_loss, users_emb, bundles_emb = model(batch, ED_drop=False)
    assert torch.isfinite(bpr_loss)
    assert c_loss is None, "GNN student must not compute contrastive loss"
    for u in users_emb:
        assert u.shape == (6, 2, student_conf["embedding_size"])
    for b in bundles_emb:
        assert b.shape == (6, 2, student_conf["embedding_size"])


def test_student_gnn_loss_backward(student_conf, graphs, batch):
    model = StudentGNN(student_conf, graphs)
    bpr_loss, _, _, _ = model(batch, ED_drop=False)
    bpr_loss.backward()
    assert model.users_feature.grad is not None
    assert model.item_gnn[0].linear.weight.grad is not None, (
        "GNN weight matrices must receive gradient"
    )
    assert torch.isfinite(model.item_gnn[0].linear.weight.grad).all()


def test_student_gnn_eval_propagate(student_conf, graphs):
    model = StudentGNN(student_conf, graphs)
    model.eval()
    with torch.no_grad():
        users_feature, bundles_feature = model.propagate(test=True)
    assert users_feature[0].shape[1] == student_conf["embedding_size"]
    assert torch.isfinite(users_feature[0]).all()
    assert torch.isfinite(bundles_feature[1]).all()


def test_student_gnn_activation_affects_output(student_conf, graphs, batch):
    """Different activation -> different loss (proves activation is applied)."""
    conf_relu = dict(student_conf)
    conf_relu["gnn_activation"] = "ReLU"
    conf_leaky = dict(student_conf)
    conf_leaky["gnn_activation"] = "LeakyReLU"

    torch.manual_seed(0)
    m_relu = StudentGNN(conf_relu, graphs)
    torch.manual_seed(0)
    m_leaky = StudentGNN(conf_leaky, graphs)

    relu_loss, _, _, _ = m_relu(batch, ED_drop=False)
    leaky_loss, _, _, _ = m_leaky(batch, ED_drop=False)
    assert not torch.isclose(relu_loss, leaky_loss, atol=1e-6)
