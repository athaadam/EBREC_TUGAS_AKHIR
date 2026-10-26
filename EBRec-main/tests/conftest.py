#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared fixtures for the EBRec KD/ES test suite.

Builds a tiny synthetic dataset (so the suite runs in seconds on CPU)
with the exact same structure as ``Datasets.graphs``:
``[u_b_graph_train, u_i_graph, b_i_graph, new_ui_graph]``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import scipy.sparse as sp
import torch

N_USERS = 12
N_BUNDLES = 8
N_ITEMS = 10

TINY_CONF = {
    "embedding_size": 16,
    "num_layers": 1,
    "device": torch.device("cpu"),
    "num_users": N_USERS,
    "num_bundles": N_BUNDLES,
    "num_items": N_ITEMS,
    "weight": 1,
    "l2_reg": 1e-4,
    "item_level_ratio": 0.0,
    "bundle_level_ratio": 0.0,
    "bundle_agg_ratio": 0.0,
    "aug_type": "ED",
    "c_temp": 0.24,
    "c_lambda": 0.03,
    "batch_size_train": 32,
    "neg_num": 1,
}


def _sp_matrix(rows, cols, pairs, dtype_val=1.0):
    if not pairs:
        return sp.csr_matrix((rows, cols), dtype=np.float32)
    idx = np.asarray(pairs, dtype=np.int32)
    vals = np.full(len(idx), dtype_val, dtype=np.float32)
    return sp.coo_matrix((vals, (idx[:, 0], idx[:, 1])), shape=(rows, cols)).tocsr()


def make_graphs():
    """Deterministic synthetic graphs matching the four sparse matrices of EBRec."""
    rng = np.random.RandomState(2022)

    ub_pairs = [(u, b) for u in range(N_USERS) for b in range(N_BUNDLES) if (u + b) % 3 == 0]
    ui_pairs = [(u, i) for u in range(N_USERS) for i in range(N_ITEMS) if (u + i) % 2 == 0]
    bi_pairs = [(b, i) for b in range(N_BUNDLES) for i in range(N_ITEMS) if (b + i) % 2 == 0]

    # new_ui_graph: original U-I plus a few pseudo interactions
    new_ui_pairs = list(ui_pairs)
    for _ in range(N_ITEMS):
        new_ui_pairs.append((int(rng.randint(N_USERS)), int(rng.randint(N_ITEMS))))

    ub_graph = _sp_matrix(N_USERS, N_BUNDLES, ub_pairs)
    ui_graph = _sp_matrix(N_USERS, N_ITEMS, ui_pairs)
    bi_graph = _sp_matrix(N_BUNDLES, N_ITEMS, bi_pairs)
    new_ui_graph = _sp_matrix(N_USERS, N_ITEMS, new_ui_pairs)
    return [ub_graph, ui_graph, bi_graph, new_ui_graph]


@pytest.fixture
def graphs():
    return make_graphs()


@pytest.fixture
def conf():
    return dict(TINY_CONF)


@pytest.fixture
def student_conf(conf):
    """Same conf but sized like a student (d_S=32, 1 layer)."""
    c = dict(conf)
    c["student_embedding_size"] = 8
    c["embedding_size"] = 8
    c["num_layers"] = 1
    return c


@pytest.fixture
def batch():
    """One mini-batch: [users, bundles] each [bs, 1+neg_num] like BundleTrainDataset."""
    users = torch.arange(6).unsqueeze(1)
    pos = torch.tensor([[0], [1], [2], [3], [4], [5]])
    neg = torch.tensor([[7], [6], [5], [4], [3], [2]])
    bundles = torch.cat([pos, neg], dim=1)
    return [users, bundles]
