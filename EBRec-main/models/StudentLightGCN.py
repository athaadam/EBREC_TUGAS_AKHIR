#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Student-LightGCN: the simplest student variant.

Propagation is the linear LightGCN propagation inherited from EBRec (neighbour
aggregation without weight matrices or activations), and the cross-view
contrastive loss is removed. Training loss is
``L = L_BPR + alpha * L_feat + beta * L_rel + lambda_2 ||Theta||^2``.
"""

from models.EBRecStudentBase import EBRecStudentBase


class StudentLightGCN(EBRecStudentBase):
    uses_contrastive = False
