"""
Tests for :class:`torch_ecg.models.transformers.Transformer`.
"""

import warnings

import pytest
import torch
import torch.nn as nn

from torch_ecg.models import Transformer
from torch_ecg.models.registry import ATTN_LAYERS


@pytest.mark.parametrize("name", ["transformer", "transformer_encoder", "Transformer"])
def test_registry_build(name: str):
    """`Transformer` is registered under its expected aliases in `ATTN_LAYERS`."""
    model = ATTN_LAYERS.build(name, input_size=16, hidden_size=32, num_heads=4, num_layers=1)
    assert isinstance(model, Transformer)
    assert model.batch_first is True


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_output_shape_and_reference_values(batch_first: bool, num_layers: int, activation: str):
    """With `input_size` divisible by `num_heads`, `Transformer` uses an identity projection,
    matches `compute_output_shape`, and reproduces a plain `nn.TransformerEncoder`."""
    torch.manual_seed(0)
    batch_size, seq_len, input_size, hidden_size, num_heads = 2, 12, 16, 32, 4
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Transformer(
            input_size=input_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=0.0,
            batch_first=batch_first,
            activation=activation,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert model.batch_first is batch_first
    assert isinstance(model.project, nn.Identity)
    assert len(model.encoder.layers) == num_layers

    ref_layer = nn.TransformerEncoderLayer(
        d_model=input_size,
        nhead=num_heads,
        dim_feedforward=hidden_size,
        dropout=0.0,
        batch_first=batch_first,
        activation=activation,
    )
    ref_encoder = nn.TransformerEncoder(ref_layer, num_layers=num_layers)
    ref_encoder.load_state_dict(model.encoder.state_dict())

    model.eval()
    ref_encoder.eval()

    x = torch.randn(batch_size, seq_len, input_size) if batch_first else torch.randn(seq_len, batch_size, input_size)
    with torch.no_grad():
        out = model(x)
        ref_out = ref_encoder(x)

    assert out.shape == model.compute_output_shape(seq_len=seq_len, batch_size=batch_size)
    assert model.compute_output_shape() == (None, None, input_size)
    torch.testing.assert_close(out, ref_out)


def test_batch_first_equivalence():
    """`batch_first=True` and `batch_first=False` produce identical results up to axis transpose."""
    torch.manual_seed(0)
    batch_size, seq_len, input_size, hidden_size, num_heads = 2, 10, 16, 32, 4
    model_bf = Transformer(
        input_size=input_size,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=2,
        dropout=0.0,
        batch_first=True,
    )
    model_sf = Transformer(
        input_size=input_size,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=2,
        dropout=0.0,
        batch_first=False,
    )
    model_sf.load_state_dict(model_bf.state_dict())
    model_bf.eval()
    model_sf.eval()

    x_bf = torch.randn(batch_size, seq_len, input_size)
    x_sf = x_bf.transpose(0, 1).contiguous()
    with torch.no_grad():
        out_bf = model_bf(x_bf)
        out_sf = model_sf(x_sf)

    torch.testing.assert_close(out_bf.transpose(0, 1), out_sf, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("batch_first", [True, False])
def test_non_divisible_input_size_projection(batch_first: bool):
    """When `input_size` is not divisible by `num_heads`, `Transformer` warns, projects down to
    the largest multiple of `num_heads`, and reports the adjusted shape."""
    torch.manual_seed(0)
    batch_size, seq_len, input_size, hidden_size, num_heads = 2, 10, 10, 24, 4
    expected_size = 8

    with pytest.warns(
        RuntimeWarning,
        match=f"`input_size` {input_size} is not divisible by `num_heads` {num_heads}, adjusted to {expected_size}",
    ):
        model = Transformer(
            input_size=input_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=1,
            dropout=0.0,
            batch_first=batch_first,
        )

    assert not isinstance(model.project, nn.Identity)
    model.eval()
    x = torch.randn(batch_size, seq_len, input_size) if batch_first else torch.randn(seq_len, batch_size, input_size)
    with torch.no_grad():
        out = model(x)
        projected = model.project(x)
        ref_out = model.encoder(projected)

    assert out.shape == model.compute_output_shape(seq_len=seq_len, batch_size=batch_size)
    assert out.shape[-1] == expected_size
    assert model.compute_output_shape() == (None, None, expected_size)
    torch.testing.assert_close(out, ref_out)

    if not batch_first:
        linear = model.project[1]
        assert isinstance(linear, nn.Linear)
        with torch.no_grad():
            expected_proj = linear(x.transpose(0, 1)).transpose(0, 1)
        torch.testing.assert_close(projected, expected_proj)


def test_dropout_eval_vs_train():
    """Dropout is deterministic in eval mode and stochastic in train mode."""
    torch.manual_seed(0)
    model = Transformer(input_size=16, hidden_size=32, num_heads=4, num_layers=2, dropout=0.5)
    x = torch.randn(3, 12, 16)

    model.eval()
    with torch.no_grad():
        eval_out_1 = model(x)
        eval_out_2 = model(x)
    assert torch.equal(eval_out_1, eval_out_2)

    model.train()
    with torch.no_grad():
        train_out_1 = model(x)
        train_out_2 = model(x)
    assert not torch.allclose(train_out_1, train_out_2)


def test_backward_gradients():
    """Gradients flow back through both the projection layer and the encoder."""
    torch.manual_seed(0)
    with pytest.warns(RuntimeWarning, match="adjusted to 8"):
        model = Transformer(input_size=10, hidden_size=24, num_heads=4, num_layers=2, dropout=0.0)
    model.train()
    x = torch.randn(2, 8, 10, requires_grad=True)
    out = model(x)
    # Use a nonconstant objective: with post-norm (norm_first=False) and default
    # LayerNorm parameters (weight=1, bias=0), each token's output sums to zero.
    out.square().sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
