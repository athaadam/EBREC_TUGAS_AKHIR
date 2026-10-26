#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Early stopping for EBRec distillation experiments.

Implements three stopping criteria behind one interface (PRD section 14):

- ES1 (CDSC): Pearson correlation r between training and validation loss over a
  window of ``W`` epochs. Stop when ``r < tau`` for ``p`` consecutive epochs.
- ES2 (representation stability): Pearson correlation ``r_rep`` between the
  flattened bundle embeddings of epoch ``t`` and ``t-1``. Stop when
  ``r_rep > tau_rep`` for ``p`` consecutive epochs.
- ES3 (patience): stop when the monitored validation metric does not improve by
  more than ``delta`` for ``p`` consecutive epochs.
- none: never stop early (full ``Emax`` epochs).

Every mode still tracks the best epoch by the monitored validation metric so the
caller can keep the best checkpoint instead of the last one.
"""

import numpy as np


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2:
        return 0.0
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    r = np.corrcoef(a, b)[0, 1]
    if np.isnan(r):
        return 0.0
    return float(r)


class EarlyStopping:
    def __init__(self, conf, es_type="none"):
        self.es_type = es_type
        self.window = int(conf.get("es_window", 5))
        self.tau = float(conf.get("es_tau", 0.5))
        self.tau_rep = float(conf.get("es_tau_rep", 0.99))
        self.delta = float(conf.get("es_delta", 0.0))
        self.patience = int(conf.get("es_patience", 3))
        self.max_epochs = int(conf.get("epochs", 100))

        self.train_losses = []
        self.val_losses = []
        self.prev_rep = None
        self.counter = 0

        self.best_metric = -np.inf
        self.best_epoch = -1

        self.last_r = None
        self.last_r_rep = None
        self.stop_epoch = None

    def step(self, epoch, train_loss, val_loss, metric, bundle_rep=None):
        """Run one epoch of bookkeeping.

        Parameters
        ----------
        epoch : int
            zero-based epoch index.
        train_loss, val_loss : float
            epoch-level losses.
        metric : float
            monitored validation metric (NDCG@20 validasi).
        bundle_rep : torch.Tensor or None
            full bundle representation used by ES2.

        Returns
        -------
        (should_stop, is_best)
        """
        self.train_losses.append(float(train_loss))
        self.val_losses.append(float(val_loss))

        prev_best = self.best_metric
        is_best = metric > self.best_metric
        if is_best:
            self.best_metric = float(metric)
            self.best_epoch = epoch

        stop = False
        if self.es_type == "ES1":
            stop = self._step_es1()
        elif self.es_type == "ES2":
            stop = self._step_es2(bundle_rep)
        elif self.es_type == "ES3":
            stop = self._step_es3(metric, prev_best)

        if epoch + 1 >= self.max_epochs:
            stop = True

        if stop and self.stop_epoch is None:
            self.stop_epoch = epoch

        return stop, is_best

    def _step_es1(self):
        if len(self.train_losses) < self.window:
            return False
        train_win = self.train_losses[-self.window:]
        val_win = self.val_losses[-self.window:]
        r = pearson(train_win, val_win)
        self.last_r = r
        if r < self.tau:
            self.counter += 1
        else:
            self.counter = 0
        return self.counter >= self.patience

    def _step_es2(self, bundle_rep):
        if bundle_rep is None:
            return False
        curr = bundle_rep.detach().cpu().reshape(-1).numpy()
        if self.prev_rep is not None:
            r = pearson(self.prev_rep, curr)
            self.last_r_rep = r
            if r > self.tau_rep:
                self.counter += 1
            else:
                self.counter = 0
        self.prev_rep = curr
        return self.counter >= self.patience

    def _step_es3(self, metric, prev_best):
        improved = metric > (prev_best + self.delta)
        if improved:
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience
