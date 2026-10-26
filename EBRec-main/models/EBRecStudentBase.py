#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared base class for the three EBRec student variants.

The base reuses the graph construction, Laplace normalisation, edge dropout and
bundle aggregation implemented by :class:`models.EBRec.EBRec`, so the student
keeps exactly the same two-level graph structure and scoring as the teacher
(fair comparison, PRD section 8). Subclasses only differ in the graph
propagation and/or the presence of the contrastive loss.

``forward`` returns ``(bpr_loss, c_loss, users_embedding, bundles_embedding)``
where the embeddings are needed to compute the distillation losses.
"""

import torch

from models.EBRec import EBRec, cal_bpr_loss


class EBRecStudentBase(EBRec):
    #: overridden by Student-CL
    uses_contrastive = False

    def __init__(self, conf, raw_graph):
        super().__init__(conf, raw_graph)

    def cal_loss(self, users_feature, bundles_feature):
        IL_users_feature, BL_users_feature = users_feature
        IL_bundles_feature, BL_bundles_feature = bundles_feature

        pred = torch.sum(IL_users_feature * IL_bundles_feature, 2) + \
            torch.sum(BL_users_feature * BL_bundles_feature, 2)
        bpr_loss = cal_bpr_loss(pred)

        c_loss = None
        if self.uses_contrastive:
            u_cross_view_cl = self.cal_c_loss(IL_users_feature, BL_users_feature)
            b_cross_view_cl = self.cal_c_loss(IL_bundles_feature, BL_bundles_feature)
            c_loss = 0.5 * (u_cross_view_cl + b_cross_view_cl)

        return bpr_loss, c_loss

    def forward(self, batch, ED_drop=False):
        if ED_drop:
            self.get_item_level_graph()
            self.get_bundle_level_graph()
            self.get_bundle_agg_graph()

        users, bundles = batch
        users_feature, bundles_feature = self.propagate()

        users_embedding = [i[users].expand(-1, bundles.shape[1], -1) for i in users_feature]
        bundles_embedding = [i[bundles] for i in bundles_feature]

        bpr_loss, c_loss = self.cal_loss(users_embedding, bundles_embedding)

        return bpr_loss, c_loss, users_embedding, bundles_embedding
