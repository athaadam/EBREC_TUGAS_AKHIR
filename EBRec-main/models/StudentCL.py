#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Student-CL: LightGCN propagation plus a lightweight contrastive loss.

It reuses the exact contrastive loss implementation of EBRec
(``EBRec.cal_c_loss``) so that the only difference with the teacher is the
(reduced) embedding dimension and layer count. Training loss is
``L = L_BPR + lambda_CL * L_C + alpha * L_feat + beta * L_rel + lambda_2 ||Theta||^2``.
"""

from models.EBRecStudentBase import EBRecStudentBase


class StudentCL(EBRecStudentBase):
    uses_contrastive = True
