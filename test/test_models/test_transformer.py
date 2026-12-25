"""
`Transformer`: the numbers of the PyTorch encoder it is built on, whatever the layout of its input, its number of layers, its activation and the place of its layer normalization; what it does about heads that do not divide its input size, or are out of range; what it says about the keyword arguments it does not read. Inside `ECG_CRNN` and `ECG_SEQ_LAB_NET`, where it is one attention among the others.
"""

import warnings
from copy import deepcopy

import pytest
import torch
import torch.nn as nn

from torch_ecg.cfg import CFG
from torch_ecg.model_configs import ECG_CRNN_CONFIG, ECG_SEQ_LAB_NET_CONFIG
from torch_ecg.models import ECG_CRNN, ECG_SEQ_LAB_NET, Transformer
from torch_ecg.models.registry import ATTN_LAYERS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_SIZE, HIDDEN_SIZE, NUM_HEADS, NUM_LAYERS = 12, 48, 3, 2
SEQ_LEN, BATCH_SIZE = 7, 2
CLASSES = ["N", "S", "V"]
N_LEADS = 2
# an input size that `num_heads` does not divide, the hidden size, the number of heads,
# and the width that the projection gives: 188 is the width of the backbone `densenet_vanilla`
_NOT_DIVISIBLE = [(10, 24, 4, 8), (188, 752, 8, 184)]


def _pytorch_encoder(
    input_size: int,
    hidden_size: int,
    num_heads: int,
    num_layers: int = 1,
    norm_first: bool = False,
    batch_first: bool = True,
    activation: str = "relu",
) -> nn.TransformerEncoder:
    """The encoder of PyTorch that `Transformer` builds, by hand."""
    layer = nn.TransformerEncoderLayer(
        d_model=input_size,
        nhead=num_heads,
        dim_feedforward=hidden_size,
        dropout=0.0,
        norm_first=norm_first,
        batch_first=batch_first,
        activation=activation,
    )
    return nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(input_size) if norm_first else None)


def _input(input_size: int, seq_len: int, batch_size: int, batch_first: bool) -> torch.Tensor:
    """A sequence of tokens, with the time steps last, or first."""
    if batch_first:
        return torch.randn(batch_size, seq_len, input_size)
    return torch.randn(seq_len, batch_size, input_size)


@pytest.mark.parametrize("name", ["transformer", "transformer_encoder", "Transformer"])
def test_registry_build(name: str):
    """`Transformer` is registered under its expected aliases in `ATTN_LAYERS`."""
    model = ATTN_LAYERS.build(name, input_size=16, hidden_size=32, num_heads=4, num_layers=1)
    assert isinstance(model, Transformer)
    assert model.batch_first is True


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("norm_first", [False, True])
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_output_shape_and_reference_values(batch_first: bool, norm_first: bool, num_layers: int, activation: str):
    """With `input_size` divisible by `num_heads`, `Transformer` uses an identity projection, gives the shape of `compute_output_shape`, and reproduces a plain `nn.TransformerEncoder` built by hand."""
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
            norm_first=norm_first,
            batch_first=batch_first,
            activation=activation,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert model.batch_first is batch_first
    assert isinstance(model.project, nn.Identity)
    assert len(model.encoder.layers) == num_layers
    # pre-LN ends with a layer normalization, post-LN has none
    assert (model.encoder.norm is not None) is norm_first

    ref_encoder = _pytorch_encoder(input_size, hidden_size, num_heads, num_layers, norm_first, batch_first, activation).eval()
    ref_encoder.load_state_dict(model.encoder.state_dict())

    model.eval()
    x = _input(input_size, seq_len, batch_size, batch_first)
    with torch.no_grad():
        out = model(x)
        ref_out = ref_encoder(x)

    assert out.shape == model.compute_output_shape(seq_len=seq_len, batch_size=batch_size)
    assert model.compute_output_shape() == (None, None, input_size)
    torch.testing.assert_close(out, ref_out)


def test_batch_first_equivalence():
    """`batch_first=True` and `batch_first=False` produce the same output, transposed, and `compute_output_shape` follows."""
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
    assert model_bf.batch_first is True and model_sf.batch_first is False
    model_sf.load_state_dict(model_bf.state_dict())
    model_bf.eval()
    model_sf.eval()

    x_bf = torch.randn(batch_size, seq_len, input_size)
    x_sf = x_bf.transpose(0, 1).contiguous()
    with torch.no_grad():
        out_bf = model_bf(x_bf)
        out_sf = model_sf(x_sf)

    assert out_bf.shape == model_bf.compute_output_shape(seq_len, batch_size) == (batch_size, seq_len, input_size)
    assert out_sf.shape == model_sf.compute_output_shape(seq_len, batch_size) == (seq_len, batch_size, input_size)
    torch.testing.assert_close(out_bf.transpose(0, 1), out_sf, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("batch_first", [True, False])
@pytest.mark.parametrize("input_size, hidden_size, num_heads, expected_size", _NOT_DIVISIBLE)
def test_non_divisible_input_size_projection(
    batch_first: bool, input_size: int, hidden_size: int, num_heads: int, expected_size: int
):
    """When `input_size` is not divisible by `num_heads`, `Transformer` warns, projects down to the largest multiple of `num_heads`, and reports the adjusted shape."""
    torch.manual_seed(0)
    batch_size, seq_len = 2, 10
    message = (
        f"`input_size` {input_size} is not divisible by `num_heads` {num_heads}, "
        f"so a linear projection first brings its {input_size} channels down to {expected_size}"
    )
    with pytest.warns(RuntimeWarning, match=message):
        model = Transformer(
            input_size=input_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_layers=1,
            dropout=0.0,
            batch_first=batch_first,
        )

    assert not isinstance(model.project, nn.Identity)
    projection = model.project if batch_first else model.project[1]
    assert (
        isinstance(projection, nn.Linear) and projection.in_features == input_size and projection.out_features == expected_size
    )
    model.eval()

    x = _input(input_size, seq_len, batch_size, batch_first)
    with torch.no_grad():
        out = model(x)
        projected = model.project(x)
        ref_encoder = _pytorch_encoder(expected_size, hidden_size, num_heads, batch_first=batch_first).eval()
        ref_encoder.load_state_dict(model.encoder.state_dict())
        ref_out = ref_encoder(projected)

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
    """Dropout is 0.1 by default, deterministic in eval mode and stochastic in train mode."""
    torch.manual_seed(0)
    assert Transformer(input_size=16, hidden_size=32, num_heads=4).encoder.layers[0].dropout.p == 0.1
    model = Transformer(input_size=16, hidden_size=32, num_heads=4, num_layers=2, dropout=0.5)
    assert model.encoder.layers[0].dropout.p == 0.5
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


@pytest.mark.parametrize("input_size, hidden_size, num_heads, expected_size", [(16, 32, 4, None)] + _NOT_DIVISIBLE)
def test_backward_gradients(input_size: int, hidden_size: int, num_heads: int, expected_size):
    """Gradients flow back through both the projection layer and the encoder."""
    torch.manual_seed(0)
    if expected_size is None:
        model = Transformer(input_size=input_size, hidden_size=hidden_size, num_heads=num_heads, num_layers=2, dropout=0.0)
    else:
        with pytest.warns(RuntimeWarning, match="so a linear projection first brings"):
            model = Transformer(input_size=input_size, hidden_size=hidden_size, num_heads=num_heads, num_layers=2, dropout=0.0)
    model.train()
    x = torch.randn(2, 8, input_size, requires_grad=True)
    out = model(x)
    # Use a nonconstant objective: with post-norm (norm_first=False) and default
    # LayerNorm parameters (weight=1, bias=0), each token's output sums to zero.
    out.square().sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0
    parameters = dict(model.named_parameters())
    for name, param in parameters.items():
        assert param.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"
    assert ("project.weight" in parameters) is (expected_size is not None)


@pytest.mark.parametrize(
    "num_heads, message",
    [
        (0, "`num_heads` must be at least 1, but got 0"),
        (13, r"`num_heads` \(13\) is greater than `input_size` \(12\)"),
    ],
)
def test_num_heads_out_of_range(num_heads: int, message: str) -> None:
    """A number of heads out of the range from 1 to `input_size` raises `ValueError`, which says why."""
    with pytest.raises(ValueError, match=message):
        Transformer(INPUT_SIZE, HIDDEN_SIZE, num_heads=num_heads)


def test_layers_are_copies() -> None:
    """The layers are copies of one layer, so that they start from the same weights."""
    model = Transformer(INPUT_SIZE, HIDDEN_SIZE, num_heads=NUM_HEADS, num_layers=3)
    assert len(model.encoder.layers) == 3
    first = model.encoder.layers[0].state_dict()
    for layer in model.encoder.layers[1:]:
        assert all(torch.equal(value, layer.state_dict()[name]) for name, value in first.items())


def test_unread_keyword_arguments() -> None:
    """A keyword argument that is not read raises `RuntimeWarning` naming it; `norm_first` and `activation` are read."""
    # spelled wrong on purpose, and passed in a dict: the scanner of misspelt keywords reads the keywords of a call
    unread = {"hidden": 1, "norm_frist": True}
    with pytest.warns(RuntimeWarning, match="it ignores the others: 'hidden', 'norm_frist'"):
        Transformer(INPUT_SIZE, HIDDEN_SIZE, num_heads=NUM_HEADS, **unread)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        Transformer(INPUT_SIZE, HIDDEN_SIZE, num_heads=NUM_HEADS, activation="gelu", norm_first=True)


def _crnn_config(rnn: str, global_pool: str) -> CFG:
    """The default config with `resnet_18`, no RNN unless told otherwise, the attention `transformer`, and a global pooling."""
    config = deepcopy(ECG_CRNN_CONFIG)
    config.cnn.name = "resnet_18"  # type: ignore
    config.rnn.name = rnn  # type: ignore
    config.attn.name = "transformer"  # type: ignore
    config.attn.transformer.hidden_size = 64  # type: ignore
    config.attn.transformer.num_heads = 4  # type: ignore
    config.global_pool = global_pool  # type: ignore
    return config


@pytest.mark.parametrize("global_pool", ["none", "max", "avg"])
@pytest.mark.parametrize("rnn", ["none", "lstm", "linear"])
def test_in_ecg_crnn(rnn: str, global_pool: str) -> None:
    """In `ECG_CRNN`, the output has the shape that `compute_output_shape` gives, whatever the RNN and the global pooling."""
    model = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=_crnn_config(rnn, global_pool)).to(DEVICE).eval()
    inp = torch.randn(BATCH_SIZE, N_LEADS, 1000).to(DEVICE)
    out = model(inp)
    # with no global pooling, the classifier gives one prediction for each time step
    seq_len = model.cnn.compute_output_shape(inp.shape[-1], BATCH_SIZE)[-1]
    expected = (BATCH_SIZE, seq_len, len(CLASSES)) if global_pool == "none" else (BATCH_SIZE, len(CLASSES))
    assert out.shape == expected
    assert out.shape == model.compute_output_shape(inp.shape[-1], inp.shape[0])


def test_in_ecg_crnn_seq_first() -> None:
    """With `batch_first` False, the attention gets the time steps first, and the model gives the same numbers."""
    seq_first = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=_crnn_config("none", "none")).eval()
    config = _crnn_config("none", "none")
    config.attn.transformer.batch_first = False  # type: ignore
    batch_first = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config).eval()
    assert seq_first.attn.batch_first is True and batch_first.attn.batch_first is False  # type: ignore
    batch_first.load_state_dict(seq_first.state_dict())
    inp = torch.randn(BATCH_SIZE, N_LEADS, 1000)
    with torch.no_grad():
        torch.testing.assert_close(seq_first(inp), batch_first(inp))


def test_in_ecg_seq_lab_net() -> None:
    """`ECG_SEQ_LAB_NET` gives one prediction for each time step with the attention."""
    config = deepcopy(ECG_SEQ_LAB_NET_CONFIG)
    config.attn.name = "transformer"  # type: ignore
    config.attn.transformer = deepcopy(ECG_CRNN_CONFIG.attn.transformer)  # type: ignore
    config.attn.transformer.hidden_size = 64  # type: ignore
    model = ECG_SEQ_LAB_NET(classes=CLASSES, n_leads=N_LEADS, config=config).to(DEVICE).eval()
    inp = torch.randn(BATCH_SIZE, N_LEADS, 1000).to(DEVICE)
    out = model(inp)
    assert out.shape == (BATCH_SIZE, model.cnn.compute_output_shape(inp.shape[-1], BATCH_SIZE)[-1], len(CLASSES))
    assert out.shape == model.compute_output_shape(inp.shape[-1], inp.shape[0])
