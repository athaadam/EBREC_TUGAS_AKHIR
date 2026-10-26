#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Graph neural network layer used by Student-GNN.

Implements ``H^(l+1) = sigma( A_hat @ H^(l) @ W^(l) )`` with a learnable weight
matrix and a nonlinear activation, as opposed to the linear LightGCN layer.
"""

import torch.nn as nn


def get_activation(name):
    if name in (None, "", "none", "identity", "Identity"):
        return nn.Identity()
    if name == "LeakyReLU":
        return nn.LeakyReLU(negative_slope=0.2)
    if hasattr(nn, name):
        return getattr(nn, name)()
    raise ValueError("Unknown activation: %s" % (name))


class GNNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, activation="LeakyReLU"):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)
        self.activation = get_activation(activation)

    def forward(self, x):
        return self.activation(self.linear(x))
