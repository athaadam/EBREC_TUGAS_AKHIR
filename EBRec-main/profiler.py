#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Profiling utilities: per-epoch time, total training time, peak GPU memory.

Follows the fair measurement protocol of the PRD (section 20):
- timing uses ``torch.cuda.synchronize()`` before/after readings,
- the first epoch (warm-up) is excluded from the per-epoch average,
- validation/eval time is tracked separately from training time,
- peak memory is read with ``torch.cuda.max_memory_allocated()`` and reset at
  the beginning of a run.
"""

import time

import torch


class Profiler:
    def __init__(self, device):
        self.device = torch.device(device)
        self.epoch_index = 0
        self.train_times = []
        self.eval_times = []
        self._train_t0 = None
        self._eval_t0 = None
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def _sync(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def start_train(self):
        self._sync()
        self._train_t0 = time.perf_counter()

    def end_train(self):
        self._sync()
        dt = time.perf_counter() - self._train_t0
        if self.epoch_index > 0:
            self.train_times.append(dt)
        return dt

    def start_eval(self):
        self._sync()
        self._eval_t0 = time.perf_counter()

    def end_eval(self):
        self._sync()
        dt = time.perf_counter() - self._eval_t0
        self.eval_times.append(dt)
        return dt

    def next_epoch(self):
        self.epoch_index += 1

    def peak_memory_gb(self):
        if self.device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
        return 0.0

    @staticmethod
    def count_params(model):
        return sum(p.numel() for p in model.parameters())

    @staticmethod
    def count_trainable_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def summary(self):
        avg_epoch = sum(self.train_times) / len(self.train_times) if self.train_times else 0.0
        return {
            "avg_epoch_time_s": avg_epoch,
            "total_train_time_s": sum(self.train_times),
            "total_eval_time_s": sum(self.eval_times),
            "epochs_timed": len(self.train_times),
            "peak_memory_gb": self.peak_memory_gb(),
        }
