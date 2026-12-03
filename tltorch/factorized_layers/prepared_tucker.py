"""Explicit inference snapshots for single Tucker Conv2d layers."""

from numbers import Integral

import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorly as tl

from .factorized_convolution import FactorizedConv
from ..factorized_tensors import TuckerTensor


def _pad_weight(weight, shape):
    padded = weight.new_zeros(shape)
    if weight.is_contiguous(memory_format=torch.channels_last):
        padded = padded.contiguous(memory_format=torch.channels_last)
    padded[tuple(slice(0, size) for size in weight.shape)].copy_(weight)
    return padded


class PreparedTuckerConv2d(nn.Module):
    """A frozen snapshot of a Tucker Conv2d, created by ``prepare_tucker_conv2d``.

    The snapshot does not share storage with the source layer. Recreate it after
    changing the source weights. It has no trainable parameters; use the source
    layer for training. Input gradients are still supported.
    """

    def __init__(self, layer, implementation, rank_alignment=None):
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
                if rank_alignment is not None:
                    r_in, r_out = self.input_weight.shape[0], self.output_weight.shape[1]
                    aligned_in = ((r_in + rank_alignment - 1) // rank_alignment) * rank_alignment
                    aligned_out = ((r_out + rank_alignment - 1) // rank_alignment) * rank_alignment
                    if (aligned_in, aligned_out) != (r_in, r_out):
                        self.input_weight = _pad_weight(self.input_weight, (aligned_in, self.input_weight.shape[1], 1, 1))
                        self.spatial_weight = _pad_weight(self.spatial_weight, (aligned_out, aligned_in, *self.spatial_weight.shape[2:]))
                        self.output_weight = _pad_weight(self.output_weight, (self.output_weight.shape[0], aligned_out, 1, 1))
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


def prepare_tucker_conv2d(layer, implementation='factorized', *, rank_alignment=None):
    """Make a frozen inference snapshot of an evaluated single Tucker Conv2d.

    ``implementation='factorized'`` precomputes the spatial kernel and runs
    three Conv2d operations. ``'reconstructed'`` snapshots the full kernel and
    runs one Conv2d; both use exactly the same source factors. The original
    layer is not modified and remains the path for training and factor gradients.
    Snapshots do not track subsequent source edits or hooks.

    For the factorized implementation, ``rank_alignment`` optionally rounds
    both channel ranks up to a positive integer multiple by zero-padding the
    prepared weights. This preserves the represented map in exact arithmetic,
    but may change floating-point results, storage, and latency. No alignment
    is applied by default.
    """
    if not isinstance(layer, FactorizedConv) or layer.order != 2 or layer.n_layers != 1:
        raise ValueError('Expected a single FactorizedConv with two spatial dimensions')
    if not isinstance(layer.weight, TuckerTensor) or len(layer.weight.shape) != 4:
        raise ValueError('Expected a Tucker factorization of a Conv2d kernel')
    if layer.training:
        raise ValueError('Set the source layer to eval mode before preparing inference')
    if implementation not in ('factorized', 'reconstructed'):
        raise ValueError("implementation must be 'factorized' or 'reconstructed'")
    if rank_alignment is not None:
        if isinstance(rank_alignment, bool) or not isinstance(rank_alignment, Integral) or rank_alignment <= 0:
            raise ValueError('rank_alignment must be a positive integer or None')
        if implementation != 'factorized':
            raise ValueError('rank_alignment is only supported for the factorized implementation')
    if any(module._forward_hooks or module._forward_pre_hooks for module in layer.modules()):
        raise ValueError('Cannot prepare a layer with forward hooks')
    return PreparedTuckerConv2d(layer, implementation, rank_alignment)
