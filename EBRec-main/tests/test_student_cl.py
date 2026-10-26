#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Student-CL (PRD: LightGCN propagation + EBRec contrastive loss)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.StudentCL import StudentCL


def test_uses_contrastive_flag(student_conf, graphs):
    model = StudentCL(student_conf, graphs)
    assert model.uses_contrastive is True


def test_forward_returns_contrastive_loss(student_conf, graphs, batch):
    model = StudentCL(student_conf, graphs)
    bpr_loss, c_loss, users_emb, bundles_emb = model(batch, ED_drop=False)
    assert torch.isfinite(bpr_loss)
    assert c_loss is not None, "Student-CL must return a contrastive loss"
    assert torch.isfinite(c_loss)
    assert c_loss.requires_grad
    assert c_loss.item() > 0.0, "cross-view InfoNCE must be positive"


def test_c_loss_matches_ebrec_implementation(student_conf, graphs, batch):
    """The CL term must be exactly 0.5*(user CL + bundle CL) from EBRec."""
    model = StudentCL(student_conf, graphs)
    _, c_loss, users_emb, bundles_emb = model(batch, ED_drop=False)

    expected = 0.5 * (
        model.cal_c_loss(users_emb[0], users_emb[1])
        + model.cal_c_loss(bundles_emb[0], bundles_emb[1])
    )
    assert torch.isclose(c_loss, expected, atol=1e-6)


def test_loss_backward(student_conf, graphs, batch):
    model = StudentCL(student_conf, graphs)
    bpr_loss, c_loss, _, _ = model(batch, ED_drop=False)
    (bpr_loss + 0.03 * c_loss).backward()
    assert model.users_feature.grad is not None
    assert torch.isfinite(model.users_feature.grad).all()


def test_cl_variant_has_same_param_count_as_lightgcn(student_conf, graphs):
    """Only difference must be the flag, not extra parameters."""
    from models.StudentLightGCN import StudentLightGCN

    cl = StudentCL(student_conf, graphs)
    lg = StudentLightGCN(student_conf, graphs)
    assert sum(p.numel() for p in cl.parameters()) == sum(
        p.numel() for p in lg.parameters()
    )


def test_grad_flows_from_c_loss_only(student_conf, graphs, batch):
    """c_loss alone must be able to update the embeddings."""
    model = StudentCL(student_conf, graphs)
    _, c_loss, _, _ = model(batch, ED_drop=False)
    model.zero_grad()
    c_loss.backward()
    assert model.users_feature.grad is not None
    assert model.users_feature.grad.abs().sum() > 0
