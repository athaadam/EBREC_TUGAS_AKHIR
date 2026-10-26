#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Teacher cache export (PRD section 11).

Definition of Done: "Teacher terlatih dan representasinya tersimpan di cache."
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

import cache_teacher as ct
from models.EBRec import EBRec
from train import TEACHER_VIEW_KEYS, load_teacher_cache

CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "savamodel",
    "Youshu",
    "teacher_cache.pt",
)

pytestmark = pytest.mark.skipif(
    not os.path.exists(CACHE_PATH), reason="no teacher cache generated yet"
)


def _cache():
    return torch.load(CACHE_PATH, map_location="cpu", weights_only=True)


def test_cache_contains_all_four_views():
    c = _cache()
    for key in TEACHER_VIEW_KEYS:
        assert key in c, "missing view %s" % key


def test_cache_metadata_is_consistent():
    c = _cache()
    assert c["num_users"] == c["IL_users"].shape[0]
    assert c["num_bundles"] == c["IL_bundles"].shape[0]
    assert c["embedding_size"] == c["IL_users"].shape[1]
    assert c["dataset"]
    assert c["source_checkpoint"]


def test_cache_shapes_and_dtype():
    c = _cache()
    du, db = c["embedding_size"], c["embedding_size"]
    assert c["IL_users"].shape == (c["num_users"], du)
    assert c["BL_users"].shape == (c["num_users"], du)
    assert c["IL_bundles"].shape == (c["num_bundles"], db)
    assert c["BL_bundles"].shape == (c["num_bundles"], db)
    for key in TEACHER_VIEW_KEYS:
        assert c[key].dtype == torch.float32


def test_cache_is_frozen_and_finite():
    c = _cache()
    for key in TEACHER_VIEW_KEYS:
        assert not c[key].requires_grad, "%s must be detached" % key
        assert torch.isfinite(c[key]).all()


def test_load_teacher_cache_returns_only_views():
    loaded = load_teacher_cache(CACHE_PATH, "cpu")
    assert set(loaded.keys()) == set(TEACHER_VIEW_KEYS)
    for k, v in loaded.items():
        assert torch.is_tensor(v)


def test_payload_save_reload_roundtrip(tmp_path, conf, graphs):
    """A freshly propagated teacher must be re-serialisable and loadable."""
    model = EBRec(conf, graphs)
    model.eval()
    with torch.no_grad():
        uf, bf = model.propagate(test=True)

    out = str(tmp_path / "teacher_cache.pt")
    payload = {
        "IL_users": uf[0].detach().cpu(),
        "BL_users": uf[1].detach().cpu(),
        "IL_bundles": bf[0].detach().cpu(),
        "BL_bundles": bf[1].detach().cpu(),
        "num_users": int(conf["num_users"]),
        "num_bundles": int(conf["num_bundles"]),
        "num_items": int(conf["num_items"]),
        "embedding_size": int(conf["embedding_size"]),
        "dataset": "synthetic",
        "source_checkpoint": "none",
    }
    torch.save(payload, out)

    reloaded = torch.load(out, map_location="cpu", weights_only=True)
    for key in TEACHER_VIEW_KEYS:
        assert torch.allclose(reloaded[key], payload[key])


def test_student_distiller_can_consume_real_cache(conf, graphs):
    """The cached teacher views must be usable by DistillLoss directly."""
    from models.DistillLoss import DistillLoss

    c = _cache()
    student_conf = dict(conf)
    student_conf["student_embedding_size"] = 8
    student_conf["embedding_size"] = c["embedding_size"]
    student_conf["kd_use_feat"] = True
    student_conf["kd_use_rel"] = True
    student_conf["kd_m"] = 4

    dl = DistillLoss(student_conf)

    n = min(6, c["num_users"])
    su = [torch.randn(n, 8), torch.randn(n, 8)]
    sb = [torch.randn(n, 8), torch.randn(n, 8)]
    tu = [c["IL_users"][:n].float(), c["BL_users"][:n].float()]
    tb = [c["IL_bundles"][:n].float(), c["BL_bundles"][:n].float()]

    feat, rel, total = dl(su, sb, tu, tb)
    assert torch.isfinite(feat)
    assert torch.isfinite(rel)
    assert torch.isfinite(total)
    total.backward()
    assert dl.proj_user.linear.weight.grad is not None
