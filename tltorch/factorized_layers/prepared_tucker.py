"""Explicit inference snapshots for single Tucker Conv2d layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorly as tl

from .factorized_convolution import FactorizedConv
from ..factorized_tensors import TuckerTensor


class PreparedTuckerConv2d(nn.Module):
    """A frozen snapshot of a Tucker Conv2d, created by ``prepare_tucker_conv2d``.

    The snapshot does not share storage with the source layer. Recreate it after
    changing the source weights. It has no trainable parameters; use the source
    layer for training. Input gradients are still supported.
    """

    def __init__(self, layer, implementation):
        super().__init__()
        self.implementation = implementation
        self.stride = tuple(int(v) for v in layer.stride)
        self.padding = tuple(int(v) for v in layer.padding)
        self.dilation = tuple(int(v) for v in layer.dilation)
        with torch.no_grad():
            weight = layer.weight
            if implementation == 'factorized':
                self.register_buffer('input_weight', weight.factors[1].T.detach().clone().unsqueeze(-1).unsqueeze(-1))
                spatial = tl.tenalg.multi_mode_dot(weight.core, weight.factors[2:], modes=[2, 3])
                self.register_buffer('spatial_weight', spatial.detach().clone())
                self.register_buffer('output_weight', weight.factors[0].detach().clone().unsqueeze(-1).unsqueeze(-1))
            else:
                self.register_buffer('dense_weight', weight.to_tensor().detach().clone())
            self.register_buffer('bias', None if layer.bias is None else layer.bias.detach().clone())
        self.eval()

    def train(self, mode=True):
        if mode:
            raise RuntimeError('Prepared Tucker snapshots are inference-only; train the source layer instead')
        return super().train(False)

    def forward(self, x):
        if self.implementation == 'reconstructed':
            return F.conv2d(x, self.dense_weight, self.bias, self.stride, self.padding, self.dilation)
        x = F.conv2d(x, self.input_weight)
        x = F.conv2d(x, self.spatial_weight, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return F.conv2d(x, self.output_weight, self.bias)


def prepare_tucker_conv2d(layer, implementation='factorized'):
    """Make a frozen inference snapshot of an evaluated single Tucker Conv2d.

    ``implementation='factorized'`` precomputes the spatial kernel and runs
    three Conv2d operations. ``'reconstructed'`` snapshots the full kernel and
    runs one Conv2d; both use exactly the same source factors. The original
    layer is not modified and remains the path for training and factor gradients.
    Snapshots do not track subsequent source edits or hooks.
    """
    if not isinstance(layer, FactorizedConv) or layer.order != 2 or layer.n_layers != 1:
        raise ValueError('Expected a single FactorizedConv with two spatial dimensions')
    if not isinstance(layer.weight, TuckerTensor) or len(layer.weight.shape) != 4:
        raise ValueError('Expected a Tucker factorization of a Conv2d kernel')
    if layer.training:
        raise ValueError('Set the source layer to eval mode before preparing inference')
    if implementation not in ('factorized', 'reconstructed'):
        raise ValueError("implementation must be 'factorized' or 'reconstructed'")
    if any(module._forward_hooks or module._forward_pre_hooks for module in layer.modules()):
        raise ValueError('Cannot prepare a layer with forward hooks')
    return PreparedTuckerConv2d(layer, implementation)
