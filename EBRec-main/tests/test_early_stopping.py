#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from early_stopping import EarlyStopping, pearson


def test_pearson_basic():
    assert np.isclose(pearson([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]), 1.0)


def test_pearson_inverse():
    assert np.isclose(pearson([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]), -1.0)


def test_pearson_constant_returns_zero():
    assert pearson([1, 1, 1], [0, 1, 2]) == 0.0
    assert pearson([1], [1]) == 0.0


def _conf(**kw):
    base = {
        "es_window": 3,
        "es_tau": 0.5,
        "es_tau_rep": 0.99,
        "es_delta": 0.0,
        "es_patience": 2,
        "epochs": 100,
    }
    base.update(kw)
    return base


def test_es3_stops_after_patience():
    es = EarlyStopping(_conf(es_type="ES3", es_patience=2, es_delta=0.0), es_type="ES3")
    # epoch 0, 1: improving -> no stop
    assert es.step(0, 1.0, 1.0, 0.10) == (False, True)
    assert es.step(1, 1.0, 1.0, 0.12) == (False, True)
    # epoch 2: flat -> counter 1, no stop
    stop, best = es.step(2, 1.0, 1.0, 0.12)
    assert not stop and not best
    # epoch 3: flat -> counter 2 -> stop
    stop, best = es.step(3, 1.0, 1.0, 0.12)
    assert stop and not best
    assert es.best_epoch == 1
    assert es.stop_epoch == 3


def test_es3_delta_threshold():
    """Improvement smaller than delta does not reset the patience counter."""
    es = EarlyStopping(
        _conf(es_type="ES3", es_patience=2, es_delta=0.001), es_type="ES3"
    )
    es.step(0, 1.0, 1.0, 0.1000)          # best 0.1000, counter 0
    stop, best = es.step(1, 1.0, 1.0, 0.1005)  # +0.0005 < delta -> counter 1
    assert not stop
    assert best  # checkpoint best still updates (raw max)
    stop, best = es.step(2, 1.0, 1.0, 0.1020)  # +0.0015 >= delta -> reset
    assert not stop and best
    stop, _ = es.step(3, 1.0, 1.0, 0.1021)     # counter 1
    assert not stop
    stop, _ = es.step(4, 1.0, 1.0, 0.1021)     # counter 2 -> stop
    assert stop
    assert es.stop_epoch == 4


def test_es3_none_never_stops_before_max():
    es = EarlyStopping(_conf(es_type="none", epochs=5), es_type="none")
    for i in range(4):
        stop, _ = es.step(i, 1.0, 1.0, 0.1 - i)
        assert not stop
    stop, _ = es.step(4, 1.0, 1.0, 0.1)
    assert stop  # reached max_epochs


def test_es1_stops_on_anti_correlation():
    """ES1: train loss down while val loss up -> r < tau for p epochs -> stop."""
    es = EarlyStopping(
        _conf(es_type="ES1", es_window=3, es_tau=0.3, es_patience=2, epochs=100),
        es_type="ES1",
    )
    stopped = False
    for i in range(10):
        train = 1.0 - 0.1 * i          # strictly decreasing
        val = 1.0 + 0.1 * i            # strictly increasing
        stop, _ = es.step(i, train, val, metric=0.01 * i)
        if i >= 3:
            assert es.last_r is not None
            assert es.last_r < 0.0
        if stop:
            stopped = True
            break
    assert stopped, "ES1 should trigger on anti-correlated loss curves"


def test_es1_not_triggered_on_correlated_curves():
    es = EarlyStopping(
        _conf(es_type="ES1", es_window=3, es_tau=0.3, es_patience=3, epochs=100),
        es_type="ES1",
    )
    for i in range(10):
        v = 1.0 - 0.1 * i
        stop, _ = es.step(i, v, v, metric=0.01 * i)
        assert not stop, "ES1 must not stop on perfectly correlated curves"
        if i >= es.window - 1:
            assert es.last_r is not None and es.last_r > 0.9


def test_es2_stops_when_representation_stable():
    es = EarlyStopping(_conf(es_type="ES2", es_tau_rep=0.99, es_patience=2), es_type="ES2")
    rep = torch.randn(8, 4)
    # first epoch only stores previous representation
    assert es.step(0, 1.0, 1.0, 0.1, bundle_rep=rep) == (False, True)
    stop, _ = es.step(1, 1.0, 1.0, 0.1, bundle_rep=rep + 1e-7)
    assert not stop and es.last_r_rep is not None and es.last_r_rep > 0.99
    stop, _ = es.step(2, 1.0, 1.0, 0.1, bundle_rep=rep + 1e-7)
    assert stop


def test_es2_not_triggered_on_changing_representation():
    es = EarlyStopping(_conf(es_type="ES2", es_tau_rep=0.99, es_patience=3), es_type="ES2")
    g = torch.Generator().manual_seed(0)
    rep = torch.randn(64, 8, generator=g)
    es.step(0, 1.0, 1.0, 0.1, bundle_rep=rep)
    for i in range(1, 6):
        rep = torch.randn(64, 8, generator=g)
        stop, _ = es.step(i, 1.0, 1.0, 0.1, bundle_rep=rep)
        assert not stop


def test_es2_ignores_none_representation():
    es = EarlyStopping(_conf(es_type="ES2", es_patience=1), es_type="ES2")
    es.step(0, 1.0, 1.0, 0.1, bundle_rep=None)
    stop, _ = es.step(1, 1.0, 1.0, 0.1, bundle_rep=None)
    assert not stop


def test_best_tracking_updates_only_on_improvement():
    es = EarlyStopping(_conf(es_type="none", epochs=5), es_type="none")
    es.step(0, 1.0, 1.0, 0.10)
    es.step(1, 1.0, 1.0, 0.09)
    es.step(2, 1.0, 1.0, 0.11)
    assert es.best_epoch == 2
    assert es.best_metric == 0.11
    es.step(3, 1.0, 1.0, 0.08)
    stop, _ = es.step(4, 1.0, 1.0, 0.07)
    assert stop  # epoch + 1 == max_epochs
    assert es.stop_epoch == 4
    assert es.best_epoch == 2  # best still points at the best metric, not last


def test_stop_epoch_recorded_once():
    es = EarlyStopping(_conf(es_type="ES3", es_patience=1, epochs=100), es_type="ES3")
    es.step(0, 1.0, 1.0, 0.10)
    stop, _ = es.step(1, 1.0, 1.0, 0.10)
    assert stop
    first = es.stop_epoch
    stop, _ = es.step(2, 1.0, 1.0, 0.10)
    assert stop
    assert es.stop_epoch == first
