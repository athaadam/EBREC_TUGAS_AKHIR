#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.DistillLoss import Projection


def test_projection_shapes():
    p = Projection(16, 64)
    x = torch.randn(4, 16)
    y = p(x)
    assert y.shape == (4, 64)
