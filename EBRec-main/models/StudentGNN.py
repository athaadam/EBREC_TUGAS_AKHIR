#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Student-GNN: propagation with weight matrices and nonlinear activations.

Same two-level graph structure as EBRec, but each propagation layer applies a
learnable weight matrix and a nonlinear activation
(``H^(l+1) = sigma(A_hat @ H^(l) @ W^(l))``). The contrastive loss is removed,
so the structural knowledge comes from the teacher through ``L_rel``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.EBRecStudentBase import EBRecStudentBase
from models.GNNLayer import GNNLayer


class StudentGNN(EBRecStudentBase):
    uses_contrastive = False

    def __init__(self, conf, raw_graph):
        super().__init__(conf, raw_graph)
        activation = conf.get("gnn_activation", "LeakyReLU")
        d = self.embedding_size
        num_layers = self.num_layers
        self.item_gnn = nn.ModuleList([GNNLayer(d, d, activation) for _ in range(num_layers)])
        self.bundle_gnn = nn.ModuleList([GNNLayer(d, d, activation) for _ in range(num_layers)])

    def _gnn_propagate(self, graph, A_feature, B_feature, layers):
        features = torch.cat((A_feature, B_feature), 0)

        all_features = [features]
        for i, layer in enumerate(layers):
            features = torch.spmm(graph, features)
            features = layer(features)
            features = features / (i + 2)
            all_features.append(F.normalize(features, p=2, dim=1))

        all_features = torch.stack(all_features, 1)
        all_features = torch.sum(all_features, dim=1).squeeze(1)

        A_feature, B_feature = torch.split(all_features, (A_feature.shape[0], B_feature.shape[0]), 0)
        return A_feature, B_feature

    def propagate(self, test=False):
        if test:
            IL_users_feature, IL_items_feature = self._gnn_propagate(
                self.item_level_graph_ori, self.users_feature, self.items_feature, self.item_gnn)
        else:
            IL_users_feature, IL_items_feature = self._gnn_propagate(
                self.item_level_graph, self.users_feature, self.items_feature, self.item_gnn)

        IL_bundles_feature = self.get_IL_bundle_rep(IL_items_feature, test)
        BIU_bundles_feature = self.get_IU_bundle_rep(IL_items_feature)
        IL_bundles_feature = (IL_bundles_feature + BIU_bundles_feature) / self.weight

        if test:
            BL_users_feature, BL_bundles_feature = self._gnn_propagate(
                self.bundle_level_graph_ori, self.users_feature, self.bundles_feature, self.bundle_gnn)
        else:
            BL_users_feature, BL_bundles_feature = self._gnn_propagate(
                self.bundle_level_graph, self.users_feature, self.bundles_feature, self.bundle_gnn)

        users_feature = [IL_users_feature, BL_users_feature]
        bundles_feature = [IL_bundles_feature, BL_bundles_feature]
        return users_feature, bundles_feature
