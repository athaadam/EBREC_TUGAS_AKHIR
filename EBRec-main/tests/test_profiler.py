#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Profiler: per-epoch time, total time, peak GPU memory (PRD section 20).

Definition of Done: "Profiler menghasilkan waktu per epoch, total waktu,
dan memori GPU puncak."
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from profiler import Profiler


class _TinyModel(torch.nn.Module):
    def __init__(self, in_dim=10, out_dim=2):
        super().__init__()
        self.fc = torch.nn.Linear(in_dim, out_dim)


def test_count_params_exact():
    model = _TinyModel()
    # 10*2 weights + 2 biases = 22
    assert Profiler.count_params(model) == 22
    assert Profiler.count_trainable_params(model) == 22


def test_count_trainable_excludes_frozen():
    model = _TinyModel()
    model.fc.weight.requires_grad_(False)
    assert Profiler.count_trainable_params(model) == 2
    assert Profiler.count_params(model) == 22


def test_warmup_epoch_excluded():
    """The first epoch is warm-up and must not be in the average."""
    p = Profiler("cpu")
    p.start_train()
    time.sleep(0.05)
    p.end_train()
    p.next_epoch()

    p.start_train()
    time.sleep(0.02)
    p.end_train()
    p.next_epoch()

    s = p.summary()
    assert s["epochs_timed"] == 1, "epoch 0 must be excluded from the average"
    assert s["avg_epoch_time_s"] > 0
    assert s["total_train_time_s"] > 0


def test_epoch_time_is_sum_not_count():
    p = Profiler("cpu")
    for _ in range(3):
        p.start_train()
        time.sleep(0.02)
        p.end_train()
        p.next_epoch()
    s = p.summary()
    assert s["epochs_timed"] == 2, "first epoch is warm-up and is excluded"
    assert s["total_train_time_s"] >= 0.04
    assert abs(s["avg_epoch_time_s"] * s["epochs_timed"] - s["total_train_time_s"]) < 1e-9


def test_eval_time_tracked_separately():
    p = Profiler("cpu")
    p.start_train()
    time.sleep(0.02)
    p.end_train()
    p.next_epoch()

    p.start_eval()
    time.sleep(0.03)
    p.end_eval()

    s = p.summary()
    assert s["total_eval_time_s"] >= 0.03
    assert s["total_train_time_s"] < s["total_eval_time_s"] + 0.05


def test_peak_memory_zero_on_cpu():
    p = Profiler("cpu")
    assert p.peak_memory_gb() == 0.0
    assert p.summary()["peak_memory_gb"] == 0.0


def test_peak_memory_on_gpu_if_available():
    if not torch.cuda.is_available():
        return
    p = Profiler("cuda")
    x = torch.randn(2000, 2000, device="cuda")
    y = x @ x
    del x, y
    assert p.peak_memory_gb() > 0.0
    assert isinstance(p.peak_memory_gb(), float)


def test_empty_summary_is_safe():
    p = Profiler("cpu")
    s = p.summary()
    assert s["epochs_timed"] == 0
    assert s["avg_epoch_time_s"] == 0.0
    assert s["total_train_time_s"] == 0.0


def test_summary_keys_required_by_csv_log():
    p = Profiler("cpu")
    p.start_train()
    p.end_train()
    p.next_epoch()
    s = p.summary()
    for key in (
        "avg_epoch_time_s",
        "total_train_time_s",
        "total_eval_time_s",
        "epochs_timed",
        "peak_memory_gb",
    ):
        assert key in s
