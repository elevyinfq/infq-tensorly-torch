import pytest
import torch

from tltorch.factorized_layers import FactorizedConv, prepare_tucker_conv2d


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('implementation', ['factorized', 'reconstructed'])
@pytest.mark.parametrize('bias', [False, True])
def test_prepared_tucker_matches_source_and_is_an_independent_snapshot(dtype, implementation, bias):
    torch.manual_seed(42)
    layer = FactorizedConv(4, 6, (3, 2), factorization='Tucker', rank=(3, 2, 2, 2),
                           stride=(2, 1), padding=(2, 1), dilation=(2, 2), bias=bias,
                           dtype=dtype)
    layer.reset_parameters(std=0.1)
    layer.eval()
    x = torch.randn(2, 4, 13, 11, dtype=dtype).to(memory_format=torch.channels_last)
    expected = layer(x)
    prepared = prepare_tucker_conv2d(layer, implementation)
    torch.testing.assert_close(prepared(x), expected, rtol=1e-5, atol=1e-6)
    assert not list(prepared.parameters())
    with torch.no_grad():
        layer.weight.core.add_(1)
        if bias:
            layer.bias.add_(1)
    torch.testing.assert_close(prepared(x), expected, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(layer(x), expected)
    with pytest.raises(RuntimeError, match='inference-only'):
        prepared.train()


def test_training_and_input_gradients():
    layer = FactorizedConv(3, 4, (3, 3), factorization='Tucker', rank=(2, 2, 3, 3), padding=1)
    layer.reset_parameters()
    with pytest.raises(ValueError, match='eval mode'):
        prepare_tucker_conv2d(layer)
    layer.eval()
    prepared = prepare_tucker_conv2d(layer)
    x = torch.randn(2, 3, 7, 7, requires_grad=True)
    prepared(x).sum().backward()
    assert x.grad is not None
    assert all(p.grad is None for p in layer.parameters())
    layer.train()
    layer(x.detach()).sum().backward()
    assert all(p.grad is not None for p in layer.weight.parameters())


def test_preparation_rejects_unsupported_layers_and_hooks():
    layer = FactorizedConv(3, 4, (3, 3), factorization='Tucker', rank=(2, 2, 3, 3)).eval()
    with pytest.raises(ValueError, match='implementation'):
        prepare_tucker_conv2d(layer, 'unknown')
    handle = layer.weight.register_forward_hook(lambda module, args, result: result)
    with pytest.raises(ValueError, match='hooks'):
        prepare_tucker_conv2d(layer)
    handle.remove()
    with pytest.raises(ValueError, match='single FactorizedConv'):
        prepare_tucker_conv2d(torch.nn.Conv2d(3, 4, 3).eval())


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('bias', [False, True])
def test_optional_rank_alignment_preserves_outputs_and_snapshot(dtype, bias):
    torch.manual_seed(123)
    layer = FactorizedConv(5, 7, (3, 3), factorization='Tucker', rank=(5, 3, 3, 3),
                           stride=2, padding=1, bias=bias, dtype=dtype).eval()
    layer.reset_parameters(std=0.1)
    plain = prepare_tucker_conv2d(layer)
    aligned = prepare_tucker_conv2d(layer, rank_alignment=4)
    assert aligned.input_weight.shape == (4, 5, 1, 1)
    assert aligned.spatial_weight.shape == (8, 4, 3, 3)
    assert aligned.output_weight.shape == (7, 8, 1, 1)
    for tensor in aligned.buffers():
        assert tensor.dtype == dtype and tensor.device == layer.weight.core.device
    x = torch.randn(2, 5, 13, 13, dtype=dtype).to(memory_format=torch.channels_last)
    torch.testing.assert_close(aligned(x), plain(x), rtol=1e-5, atol=1e-6)
    assert torch.count_nonzero(aligned.input_weight[3:]) == 0
    assert torch.count_nonzero(aligned.spatial_weight[5:]) == 0
    assert torch.count_nonzero(aligned.spatial_weight[:, 3:]) == 0
    assert torch.count_nonzero(aligned.output_weight[:, 5:]) == 0
    with torch.no_grad(): layer.weight.core.add_(1)
    torch.testing.assert_close(aligned(x), plain(x), rtol=1e-5, atol=1e-6)


def test_rank_alignment_noop_and_validation():
    layer = FactorizedConv(4, 6, (3, 3), factorization='Tucker', rank=(4, 2, 3, 3)).eval()
    layer.reset_parameters(std=0.1)
    plain = prepare_tucker_conv2d(layer)
    aligned = prepare_tucker_conv2d(layer, rank_alignment=2)
    for name in ('input_weight', 'spatial_weight', 'output_weight'):
        assert getattr(plain, name).shape == getattr(aligned, name).shape
        torch.testing.assert_close(getattr(plain, name), getattr(aligned, name), rtol=0, atol=0)
    for value in (0, -1, True, 1.5, '8'):
        with pytest.raises(ValueError, match='rank_alignment'):
            prepare_tucker_conv2d(layer, rank_alignment=value)
    with pytest.raises(ValueError, match='factorized'):
        prepare_tucker_conv2d(layer, 'reconstructed', rank_alignment=8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_alignment_cuda_fp16_channels_last():
    layer = FactorizedConv(128, 256, (3, 3), stride=2, padding=1,
                           factorization='Tucker', rank=(149, 74, 3, 3),
                           bias=True, device='cuda', dtype=torch.float16).eval()
    layer.reset_parameters(std=0.02)
    plain = prepare_tucker_conv2d(layer).to(memory_format=torch.channels_last)
    aligned = prepare_tucker_conv2d(layer, rank_alignment=8).to(memory_format=torch.channels_last)
    x = torch.randn(1, 128, 28, 28, device='cuda', dtype=torch.float16).to(memory_format=torch.channels_last)
    assert aligned.spatial_weight.shape == (152, 80, 3, 3)
    assert aligned.spatial_weight.is_contiguous(memory_format=torch.channels_last)
    assert all(t.device.type == 'cuda' and t.dtype == torch.float16 for t in aligned.buffers())
    torch.testing.assert_close(aligned(x), plain(x), rtol=0.01, atol=0.001)
