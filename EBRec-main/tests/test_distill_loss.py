#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Distillation losses: projection layer, L_feat, L_rel (PRD section 13).

Definition of Done: "L_feat dan L_rel menghasilkan nilai yang valid dan
dapat dimatikan terpisah."
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.DistillLoss import DistillLoss, Projection


def _conf(**kw):
    base = {
        "student_embedding_size": 8,
        "embedding_size": 16,
        "kd_use_feat": True,
        "kd_use_rel": True,
        "kd_alpha": 1.0,
        "kd_beta": 1.0,
        "kd_rho": 0.25,
        "kd_m": 4,
        "kd_rel_entity": "both",
    }
    base.update(kw)
    return base


def _views(bs=6, d=8, n_views=1):
    return [torch.randn(bs, d) for _ in range(n_views)]


def test_projection_no_bias():
    p = Projection(8, 16)
    assert p.linear.bias is None
    assert p.linear.in_features == 8
    assert p.linear.out_features == 16


def test_projection_gradient_flows():
    p = Projection(8, 16)
    x = torch.randn(3, 8, requires_grad=True)
    p(x).sum().backward()
    assert x.grad is not None
    assert p.linear.weight.grad is not None


def test_feat_loss_zero_when_equal():
    """Student == teacher after projection => L_feat == 0."""
    conf = _conf(kd_use_rel=False, kd_use_feat=True)
    dl = DistillLoss(conf)
    # choose student so that proj(student) == teacher exactly, per entity type
    su = torch.randn(5, 8)
    sb = torch.randn(5, 8)
    with torch.no_grad():
        tv = su @ dl.proj_user.linear.weight.t()
        tb = sb @ dl.proj_bundle.linear.weight.t()
    feat, rel, total = dl([su], [sb], [tv], [tb])
    assert feat.item() == 0.0
    assert rel.item() == 0.0
    assert abs(total.item()) < 1e-8


def test_feat_loss_positive_when_different():
    conf = _conf(kd_use_rel=False, kd_use_feat=True)
    dl = DistillLoss(conf)
    feat, rel, total = dl(_views(d=8), _views(d=8), _views(d=16), _views(d=16))
    assert feat.item() > 0
    assert torch.isclose(total, dl.alpha * feat)


def test_feat_loss_averages_over_views():
    """Multi-view loss must be the mean of per-view losses, not their sum."""
    conf = _conf(kd_use_rel=False, kd_use_feat=True)
    dl = DistillLoss(conf)
    sv1, sv2 = torch.randn(6, 8), torch.randn(6, 8)
    sb1, sb2 = torch.randn(6, 8), torch.randn(6, 8)
    with torch.no_grad():
        # view 1: mismatched teacher -> contributes A
        tv1 = torch.randn(6, 16)
        tb1 = torch.randn(6, 16)
        a_user = torch.nn.functional.mse_loss(dl.proj_user(sv1), tv1)
        a_bundle = torch.nn.functional.mse_loss(dl.proj_bundle(sb1), tb1)
        a = 0.5 * (a_user + a_bundle)
        # view 2: teacher equals projection -> contributes 0
        tv2 = dl.proj_user(sv2)
        tb2 = dl.proj_bundle(sb2)
    feat, _, _ = dl([sv1, sv2], [sb1, sb2], [tv1, tv2], [tb1, tb2])
    assert torch.isfinite(feat)
    assert torch.isclose(feat, 0.5 * a, atol=1e-6), "loss must average over views"


def test_rel_loss_only():
    conf = _conf(kd_use_feat=False, kd_use_rel=True)
    dl = DistillLoss(conf)
    feat, rel, total = dl(_views(d=8), _views(d=8), _views(d=16), _views(d=16))
    assert feat.item() == 0.0, "L_feat must be 0 when disabled"
    assert rel.item() > 0
    assert torch.isclose(total, dl.beta * rel)


def test_feat_only_disables_rel():
    conf = _conf(kd_use_feat=True, kd_use_rel=False)
    dl = DistillLoss(conf)
    feat, rel, total = dl(_views(d=8), _views(d=8), _views(d=16), _views(d=16))
    assert rel.item() == 0.0, "L_rel must be 0 when disabled"
    assert feat.item() > 0
    assert torch.isclose(total, dl.alpha * feat)


def test_both_disabled_gives_zero_total():
    conf = _conf(kd_use_feat=False, kd_use_rel=False)
    dl = DistillLoss(conf)
    feat, rel, total = dl(_views(d=8), _views(d=8), _views(d=16), _views(d=16))
    assert feat.item() == 0.0
    assert rel.item() == 0.0
    assert total.item() == 0.0


def test_alpha_beta_weights():
    conf = _conf(kd_alpha=2.0, kd_beta=3.0)
    dl = DistillLoss(conf)
    su, sb = _views(d=8), _views(d=8)
    tu, tb = _views(d=16), _views(d=16)
    feat, rel, total = dl(su, sb, tu, tb)
    assert torch.isclose(total, 2.0 * feat + 3.0 * rel, atol=1e-5)


def test_subset_cap_m():
    """For n <= m, all entities are used; for n > m, exactly m are sampled."""
    conf = _conf(kd_m=4)
    dl = DistillLoss(conf)
    assert dl._subset_idx(3, torch.device("cpu")).numel() == 3
    assert dl._subset_idx(4, torch.device("cpu")).numel() == 4
    assert dl._subset_idx(100, torch.device("cpu")).numel() == 4


def test_rel_entity_modes():
    for mode in ("both", "user", "bundle"):
        conf = _conf(kd_rel_entity=mode, kd_use_feat=False)
        dl = DistillLoss(conf)
        feat, rel, total = dl(_views(d=8), _views(d=8), _views(d=16), _views(d=16))
        assert torch.isfinite(rel)
        assert rel.item() >= 0


def test_single_row_batch_skips_rel():
    """L_rel needs pairwise similarity; a 1-row batch must return 0, not NaN."""
    conf = _conf(kd_use_feat=True, kd_use_rel=True)
    dl = DistillLoss(conf)
    su = [torch.randn(1, 8)]
    tu = [torch.randn(1, 16)]
    feat, rel, total = dl(su, su, tu, tu)
    assert torch.isfinite(rel)
    assert rel.item() == 0.0
    assert torch.isfinite(total)


def test_teacher_views_detached():
    """Teacher tensors must not receive gradient (frozen teacher)."""
    conf = _conf()
    dl = DistillLoss(conf)
    tu = [torch.randn(6, 16, requires_grad=True)]
    tb = [torch.randn(6, 16, requires_grad=True)]
    feat, rel, total = dl(_views(d=8), _views(d=8), tu, tb)
    total.backward()
    assert tu[0].grad is None, "teacher must stay frozen"
    assert tb[0].grad is None, "teacher must stay frozen"
    assert dl.proj_user.linear.weight.grad is not None


def test_gradient_reaches_projection_and_student():
    conf = _conf()
    dl = DistillLoss(conf)
    su = [torch.randn(6, 8, requires_grad=True)]
    sb = [torch.randn(6, 8, requires_grad=True)]
    tu = [torch.randn(6, 16)]
    tb = [torch.randn(6, 16)]
    feat, rel, total = dl(su, sb, tu, tb)
    total.backward()
    assert su[0].grad is not None and torch.isfinite(su[0].grad).all()
    assert dl.proj_bundle.linear.weight.grad is not None


def test_large_batch_uses_subset_under_kl():
    """A batch larger than m must still produce a finite KL term."""
    conf = _conf(kd_m=4, kd_use_feat=False, kd_use_rel=True)
    dl = DistillLoss(conf)
    su = _views(bs=32, d=8)
    tu = _views(bs=32, d=16)
    feat, rel, total = dl(su, su, tu, tu)
    assert torch.isfinite(rel)
    assert rel.item() >= 0
