#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Knowledge distillation losses for EBRec students (PRD section 13).

- ``Projection``: linear layer ``d_s -> d_t`` used only while computing the
  distillation losses (never at inference time).
- ``L_feat``: mean squared error between the projected student representation
  and the (cached, frozen) teacher representation, per view.
- ``L_rel``: KL divergence between the row-softmax similarity distributions of
  teacher and student, computed on a sampled subset of ``m`` entities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Projection(nn.Module):
    def __init__(self, d_s, d_t):
        super().__init__()
        self.linear = nn.Linear(d_s, d_t, bias=False)

    def forward(self, x):
        return self.linear(x)


class DistillLoss(nn.Module):
    def __init__(self, conf):
        super().__init__()
        d_s = int(conf["student_embedding_size"])
        d_t = int(conf["embedding_size"])

        self.proj_user = Projection(d_s, d_t)
        self.proj_bundle = Projection(d_s, d_t)

        self.use_feat = bool(conf.get("kd_use_feat", True))
        self.use_rel = bool(conf.get("kd_use_rel", True))
        self.alpha = float(conf.get("kd_alpha", 1.0))
        self.beta = float(conf.get("kd_beta", 1.0))
        self.rho = float(conf.get("kd_rho", 0.25))
        self.m = int(conf.get("kd_m", 256))
        self.rel_entity = conf.get("kd_rel_entity", "both")

    def _feat_loss(self, proj, s_views, t_views):
        loss = None
        for sv, tv in zip(s_views, t_views):
            cur = F.mse_loss(proj(sv), tv.detach())
            loss = cur if loss is None else loss + cur
        return loss / len(s_views)

    def _combined(self, proj, views):
        parts = [v if proj is None else proj(v) for v in views]
        return torch.cat(parts, dim=1)

    def _subset_idx(self, n, device):
        if n <= self.m:
            return torch.arange(n, device=device)
        return torch.randperm(n, device=device)[: self.m]

    def _rel_loss(self, s, t):
        s = F.normalize(s, p=2, dim=1)
        t = F.normalize(t, p=2, dim=1)
        log_p_s = F.log_softmax(torch.matmul(s, s.t()) / self.rho, dim=1)
        p_t = F.softmax(torch.matmul(t, t.t()) / self.rho, dim=1)
        return F.kl_div(log_p_s, p_t, reduction="batchmean")

    def forward(self, student_users, student_bundles, teacher_users, teacher_bundles):
        """Compute the distillation losses of one mini-batch.

        student_users   : [IL, BL] each [bs, d_s]
        student_bundles : [IL, BL] each [bs, d_s]   (positive bundle only)
        teacher_users   : [IL, BL] each [bs, d_t]   (from cache, no grad)
        teacher_bundles : [IL, BL] each [bs, d_t]   (from cache, no grad)
        """
        device = student_users[0].device
        feat = torch.zeros((), device=device)
        rel = torch.zeros((), device=device)

        if self.use_feat:
            fu = self._feat_loss(self.proj_user, student_users, teacher_users)
            fb = self._feat_loss(self.proj_bundle, student_bundles, teacher_bundles)
            feat = 0.5 * (fu + fb)

        if self.use_rel:
            rels = []
            n = student_users[0].shape[0]
            if n > 1 and self.rel_entity in ("both", "user"):
                idx = self._subset_idx(n, device)
                su = self._combined(self.proj_user, [v[idx] for v in student_users])
                tu = self._combined(None, [v[idx] for v in teacher_users]).detach()
                rels.append(self._rel_loss(su, tu))
            if n > 1 and self.rel_entity in ("both", "bundle"):
                idx = self._subset_idx(n, device)
                sb = self._combined(self.proj_bundle, [v[idx] for v in student_bundles])
                tb = self._combined(None, [v[idx] for v in teacher_bundles]).detach()
                rels.append(self._rel_loss(sb, tb))
            if rels:
                rel = sum(rels) / len(rels)

        total = self.alpha * feat + self.beta * rel
        return feat, rel, total
