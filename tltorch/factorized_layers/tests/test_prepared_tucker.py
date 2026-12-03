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
