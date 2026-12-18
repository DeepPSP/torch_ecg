"""
test of the classes from models._nets.py

TODO: add more test for error raising
"""

import functools
import inspect
import itertools
import math
import operator
import warnings
from typing import Tuple

import pytest
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence
from tqdm.auto import tqdm

from torch_ecg.models._nets import (  # Normalizations,; DeformConv,; "BAMBlock",; "CoordAttention",; "GEBlock",; "SKBlock",; internal
    CBA,
    CRF,
    MLP,
    Activations,
    AntiAliasConv,
    AttentionWithContext,
    AttentivePooling,
    BidirectionalLSTM,
    BlurPool,
    Bn_Activation,
    BranchedConv,
    CBAMBlock,
    Conv_Bn_Activation,
    DownSample,
    DropPath,
    ExtendedCRF,
    GlobalContextBlock,
    Initializers,
    MLDecoder,
    MultiConv,
    MultiHeadAttention,
    NonLocalBlock,
    SEBlock,
    SelfAttention,
    SeparableConv,
    SeqLin,
    SpaceToDepth,
    StackedLSTM,
    ZeroPad1d,
    ZeroPadding,
    _ScaledDotProductAttention,
    get_activation,
    get_normalization,
    make_attention_layer,
)
from torch_ecg.utils.utils_nn import compute_receptive_field

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4
IN_CHANNELS = 12
SEQ_LEN = 2000
SAMPLE_INPUT = torch.randn(BATCH_SIZE, IN_CHANNELS, SEQ_LEN).to(DEVICE)


@torch.no_grad()
def test_activations():
    for name in Activations:
        act = get_activation(name)
        assert act == Activations[name]
        if name == "softmax":
            kw = dict(dim=-1)
        else:
            kw = {}
        act = get_activation(name, kw).to(DEVICE)
        if name not in ["glu"]:
            assert act(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    act = get_activation("leaky", kw_act=dict(negative_slope=0.1))
    assert act.negative_slope == 0.1

    mish = torch.nn.Mish()
    act = get_activation(mish)
    assert act is mish

    class SomeClass:
        def __init__(self, a, b):
            self.a = a
            self.b = b

    with pytest.raises(ValueError, match="activation `.+` not supported"):
        get_activation("not_supported")
    with pytest.raises(ValueError, match="activation `.+` not supported"):
        get_activation(123)
    with pytest.raises(ValueError, match="activation `.+` not supported"):
        get_activation(SomeClass(1, 2))
    with pytest.raises(ValueError, match="activation `.+` not supported"):
        get_activation(SomeClass)


@torch.no_grad()
def test_normalization():
    assert get_normalization(None) is None

    bn = torch.nn.BatchNorm1d(IN_CHANNELS).to(DEVICE)

    assert get_normalization("batch_norm") == torch.nn.BatchNorm1d
    assert isinstance(
        get_normalization("batch_normalization", kw_norm=dict(num_features=IN_CHANNELS)),
        torch.nn.BatchNorm1d,
    )
    assert get_normalization("batch_normalization", kw_norm=dict(num_features=IN_CHANNELS)) != bn
    assert get_normalization(bn, kw_norm=dict(num_features=IN_CHANNELS)) == bn

    norm = get_normalization("batch_norm", kw_norm=dict(num_features=IN_CHANNELS, momentum=0.01)).to(DEVICE)
    assert norm.momentum == 0.01
    assert norm(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    norm = get_normalization("group_norm", kw_norm=dict(num_channels=IN_CHANNELS, num_groups=IN_CHANNELS)).to(DEVICE)
    assert norm(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    norm = get_normalization("group_norm", kw_norm=dict(num_features=IN_CHANNELS, num_groups=IN_CHANNELS)).to(DEVICE)
    assert norm(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    norm = get_normalization("layer_norm", kw_norm=dict(normalized_shape=SEQ_LEN)).to(DEVICE)
    assert norm(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    norm = get_normalization("instance_norm", kw_norm=dict(num_features=IN_CHANNELS)).to(DEVICE)
    assert norm(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    norm = get_normalization("local_response_norm", kw_norm=dict(size=IN_CHANNELS // 4)).to(DEVICE)
    assert norm(SAMPLE_INPUT).shape == SAMPLE_INPUT.shape

    class SomeClass:
        def __init__(self, a, b):
            self.a = a
            self.b = b

    with pytest.raises(ValueError, match="normalization `.+` not supported"):
        get_normalization("not_supported")
    with pytest.raises(ValueError, match="normalization `.+` not supported"):
        get_normalization(123)
    with pytest.raises(ValueError, match="normalization `.+` not supported"):
        get_normalization(SomeClass(1, 2))
    with pytest.raises(ValueError, match="normalization `.+` not supported"):
        get_normalization(SomeClass)


def test_initializer():
    for name in Initializers:
        assert inspect.isfunction(Initializers[name])


@torch.no_grad()
def test_ba():
    grid = itertools.product(
        ["batch_norm", "group_norm"],  # norm
        ["mish", "leaky"],  # activation
        [0.0, 0.1, {"p": 0.3, "type": None}, {"p": 0.3, "type": "1d"}],  # dropout
    )
    for norm, activation, dropout in grid:
        if norm == "group_norm":
            kw_norm = dict(num_groups=IN_CHANNELS)
        else:
            kw_norm = None
        ba = Bn_Activation(
            num_features=IN_CHANNELS,
            norm=norm,
            activation=activation,
            kw_norm=kw_norm,
            dropout=dropout,
        ).to(DEVICE)
        ba.eval()
        assert ba(SAMPLE_INPUT).shape == ba.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
        assert ba.compute_receptive_field() == 1

    with pytest.raises(ValueError, match="normalization `.+` not supported"):
        Bn_Activation(num_features=IN_CHANNELS, norm="not_supported")

    with pytest.raises(ValueError, match="unknown type of normalization: `.+`"):
        Bn_Activation(num_features=IN_CHANNELS, norm=1)


@torch.no_grad()
def test_cba():
    grid_dict = dict(
        kernel_size=[1, 2, 11, 16],  # kernel_size
        stride=[1, 2, 5],  # stride
        padding=[None, 0, 2],  # padding
        dilation=[1, 2, 7],  # dilation
        groups=[1, 2, IN_CHANNELS],  # groups
        norm=[None, True, "group_norm"],  # norm
        activation=[None, "leaky"],  # activation
        bias=[True, False],  # bias
        ordering=[
            "cab",
            "bac",
            "bca",
            "acb",
            "bc",
            "cb",
            "ac",
            "ca",
        ],  # ordering
        conv_type=[None, "separable", "aa"],  # conv_type
        alpha=[None, 2],  # alpha (width_multiplier)
    )
    grid = itertools.product(*grid_dict.values())
    grid_len = functools.reduce(operator.mul, map(len, grid_dict.values()))
    for (
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        norm,
        activation,
        bias,
        ordering,
        conv_type,
        alpha,
    ) in tqdm(grid, mininterval=3.0, total=grid_len, desc="Testing CBA", dynamic_ncols=True):
        if not norm and "b" in ordering:
            continue
        if norm and "b" not in ordering:
            continue
        if not activation and "a" in ordering:
            continue
        if activation and "a" not in ordering:
            continue
        config = dict(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            norm=norm,
            activation=activation,
            bias=bias,
            ordering=ordering,
            conv_type=conv_type,
            alpha=alpha,
        )
        cba = Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 8,
            **config,
        ).to(DEVICE)
        cba.eval()
        assert cba(SAMPLE_INPUT).shape == cba.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
        assert cba.compute_receptive_field() == compute_receptive_field(
            kernel_sizes=kernel_size,
            strides=stride,
            dilations=dilation,
        )

    cba = CBA(
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS * 4,
        kernel_size=11,
        stride=3,
        activation="relu6",
        groups=1,
    ).to(DEVICE)
    assert [item.__class__.__name__ for item in cba.children()] == [
        "Conv1d",
        "BatchNorm1d",
        "ReLU6",
    ]
    assert cba(SAMPLE_INPUT).shape == cba.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    cab = CBA(
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS * 4,
        kernel_size=5,
        stride=1,
        activation="relu6",
        groups=12,
        ordering="cab",
    ).to(DEVICE)
    assert [item.__class__.__name__ for item in cab.children()] == [
        "Conv1d",
        "ReLU6",
        "BatchNorm1d",
    ]
    assert cab(SAMPLE_INPUT).shape == cab.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    bac = CBA(
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS * 4,
        kernel_size=5,
        stride=1,
        activation="mish",
        groups=12,
        ordering="bac",
    ).to(DEVICE)
    assert [item.__class__.__name__ for item in bac.children()] == [
        "BatchNorm1d",
        "Mish",
        "Conv1d",
    ]
    assert bac(SAMPLE_INPUT).shape == bac.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)

    with pytest.raises(AssertionError, match="convolution must be included"):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 4,
            kernel_size=5,
            stride=1,
            ordering="ab",
            activation="gelu",
        )

    with pytest.raises(
        AssertionError,
        match="`width_multiplier` .+ makes `out_channels` .+ not divisible by `groups`",
    ):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            groups=12,
            width_multiplier=1.5,
            activation="gelu",
        )

    with pytest.raises(NotImplementedError, match="convolution of type `.+` not implemented yet"):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            conv_type="deformable",
        )

    with pytest.raises(ValueError, match="initializer `.+` not supported"):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            kernel_initializer="not_supported",
        )

    with pytest.raises(ValueError, match="normalization `.+` not supported"):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            norm="not_supported",
        )

    with pytest.raises(ValueError, match="unknown type of normalization: `.+`"):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            norm=1,
        )

    with pytest.raises(ValueError, match="`ordering` \\(.+\\) not supported"):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            activation="gelu",
            ordering="abc",
        )

    with pytest.warns(
        RuntimeWarning,
        match="normalization is specified by `norm` but not included in `ordering`",
    ):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            groups=IN_CHANNELS // 2,
            norm="group_norm",
            ordering="ca",
        )
    with pytest.warns(
        RuntimeWarning,
        match="normalization is specified in `ordering` but not by `norm`",
    ):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            groups=IN_CHANNELS // 2,
            norm=None,
            ordering="cab",
        )
    with pytest.warns(
        RuntimeWarning,
        match="activation is specified by `activation` but not included in `ordering`",
    ):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            groups=IN_CHANNELS // 2,
            activation="relu",
            ordering="cb",
        )
    with pytest.warns(
        RuntimeWarning,
        match="activation is specified in `ordering` but not by `activation`",
    ):
        Conv_Bn_Activation(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 3,
            kernel_size=5,
            stride=1,
            groups=IN_CHANNELS // 2,
            activation=None,
            ordering="cab",
        )


@torch.no_grad()
def test_multi_conv():
    mc = MultiConv(
        in_channels=IN_CHANNELS,
        out_channels=[IN_CHANNELS * 4, IN_CHANNELS * 8, IN_CHANNELS * 16],
        filter_lengths=5,
        subsample_lengths=[1, 2, 1],
        dilations=2,
        groups=IN_CHANNELS // 2,
        dropouts=[0.1, {"p": 0.3, "type": None}, {"p": 0.3, "type": "1d"}],
        activation="mish",
    ).to(DEVICE)
    mc.eval()
    assert mc(SAMPLE_INPUT).shape == mc.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert mc.in_channels == IN_CHANNELS
    assert mc.compute_receptive_field() == compute_receptive_field(
        kernel_sizes=[5, 5, 5],
        strides=[1, 2, 1],
        dilations=[2, 2, 2],
    )


@torch.no_grad()
def test_branched_conv():
    bc_config = dict(
        in_channels=IN_CHANNELS,
        out_channels=[
            [IN_CHANNELS * 4, IN_CHANNELS * 8, IN_CHANNELS * 16, IN_CHANNELS * 32],
            [IN_CHANNELS * 8, IN_CHANNELS * 32],
        ],
        filter_lengths=[5, [3, 7]],
        subsample_lengths=2,
        dilations=[[1, 2, 1, 2], [4, 8]],
        groups=IN_CHANNELS // 2,
        dropouts=[[0.0, 0.2, 0.2, {"p": 0.1, "type": "1d"}], {"p": 0.3, "type": "1d"}],
    )
    bc = BranchedConv(**bc_config).to(DEVICE)
    bc.eval()
    out_tensors = bc(SAMPLE_INPUT)
    assert isinstance(out_tensors, list) and len(out_tensors) == 2
    assert all([isinstance(t, torch.Tensor) for t in out_tensors]), [type(t) for t in out_tensors]
    assert [t.shape for t in out_tensors] == bc.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert bc.in_channels == IN_CHANNELS
    bc_config["dropouts"] = {"p": 0.2, "type": "1d"}
    bc = BranchedConv(**bc_config).to(DEVICE)
    bc.eval()
    out_tensors = bc(SAMPLE_INPUT)
    assert isinstance(out_tensors, list) and len(out_tensors) == 2
    assert all([isinstance(t, torch.Tensor) for t in out_tensors]), [type(t) for t in out_tensors]
    assert [t.shape for t in out_tensors] == bc.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert bc.in_channels == IN_CHANNELS
    receptive_fields = bc.compute_receptive_field()
    assert isinstance(receptive_fields, tuple) and len(receptive_fields) == 2
    assert all([isinstance(t, int) for t in receptive_fields]), [type(t) for t in receptive_fields]
    assert receptive_fields[0] == compute_receptive_field(
        kernel_sizes=[5, 5, 5, 5],
        strides=[2, 2, 2, 2],
        dilations=[1, 2, 1, 2],
    )
    assert receptive_fields[1] == compute_receptive_field(
        kernel_sizes=[3, 7],
        strides=[2, 2],
        dilations=[4, 8],
    )


@torch.no_grad()
def test_separable_conv():
    sc = SeparableConv(
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS * 4,
        kernel_size=7,
        stride=2,
        padding=3,
        dilation=2,
        groups=IN_CHANNELS // 3,
    ).to(DEVICE)
    sc.eval()
    assert sc(SAMPLE_INPUT).shape == sc.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert sc.in_channels == IN_CHANNELS


@torch.no_grad()
def test_deform_conv():
    pass  # NOT IMPLEMENTED


@torch.no_grad()
def test_blur_pool():
    grid = itertools.product(
        [1, 2, 5],  # down_scale
        range(1, 8),  # filt_size
        ["reflect", "replicate", "zero"],  # pad_type
        [0, 1, 2],  # pad_off
    )
    for down_scale, filt_size, pad_type, pad_off in grid:
        bp = BlurPool(
            in_channels=IN_CHANNELS,
            down_scale=down_scale,
            filt_size=filt_size,
            pad_type=pad_type,
            pad_off=pad_off,
        ).to(DEVICE)
        bp.eval()
        assert bp(SAMPLE_INPUT).shape == bp.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert bp.in_channels == IN_CHANNELS
    repr(bp)

    with pytest.raises(NotImplementedError, match="Filter size of `\\d+` is not implemented"):
        BlurPool(in_channels=IN_CHANNELS, down_scale=3, filt_size=10)
    with pytest.raises(NotImplementedError, match="Padding type of `.+` is not implemented"):
        BlurPool(in_channels=IN_CHANNELS, down_scale=3, pad_type="xxx")


@torch.no_grad()
def test_anti_alias_conv():
    aac = AntiAliasConv(
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS * 4,
        kernel_size=11,
        stride=1,
        padding=5,
        dilation=2,
        groups=IN_CHANNELS // 4,
    ).to(DEVICE)
    aac.eval()
    assert aac(SAMPLE_INPUT).shape == aac.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    aac = AntiAliasConv(
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS * 4,
        kernel_size=11,
        stride=3,
        padding=None,
        dilation=2,
        groups=IN_CHANNELS // 2,
    ).to(DEVICE)
    aac.eval()
    assert aac(SAMPLE_INPUT).shape == aac.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert aac.in_channels == IN_CHANNELS


@torch.no_grad()
def test_down_sample():
    grid = itertools.product(
        [1, 2, 5],  # down_scale
        ["max", "avg", "lp", "conv", "blur"],  # mode
        [True, False],  # norm
        [None, 5, 11],  # kernel_size
        [None, IN_CHANNELS * 2],  # out_channels
        [0, 1],  # padding
    )
    for down_scale, mode, norm, kernel_size, out_channels, padding in grid:
        if padding > (kernel_size or down_scale) // 2:
            continue  # a pooling can not pad more than half of its window
        ds = DownSample(
            in_channels=IN_CHANNELS,
            down_scale=down_scale,
            mode=mode,
            norm=norm,
            kernel_size=kernel_size,
            out_channels=out_channels,
            padding=padding,
        ).to(DEVICE)
        ds.eval()
        assert ds(SAMPLE_INPUT).shape == ds.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert ds.in_channels == IN_CHANNELS

    for mode in ["nearest", "area", "linear", "lse"]:
        with pytest.raises(NotImplementedError):
            ds = DownSample(in_channels=IN_CHANNELS, down_scale=2, mode=mode)


def _run_lstm_layers(slstm: StackedLSTM, input: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run the LSTM layers and the dropout layers of a `StackedLSTM` one by one.

    Returns what the last LSTM layer returns: its output sequence,
    with its final hidden state and its final cell state.

    """
    output, hx = input, None
    for module in slstm:
        if isinstance(module, torch.nn.LSTM):
            output, hx = module(output)
        else:
            output = module(output)
    return output, hx


@torch.no_grad()
def test_bidirectional_lstm():
    grid = itertools.product(
        [1, 2, 3],  # num_layers
        [True, False],  # bias
        [0.0, 0.1, 0.5],  # dropout
        [True, False],  # return_sequences
    )
    sample_input = torch.randn(SEQ_LEN // 50, BATCH_SIZE, IN_CHANNELS).to(DEVICE)
    for num_layers, bias, dropout, return_sequences in grid:
        if num_layers == 1:
            dropout = 0.0
        bi_lstm = BidirectionalLSTM(
            input_size=IN_CHANNELS,
            hidden_size=IN_CHANNELS * 2,
            num_layers=num_layers,
            bias=bias,
            dropout=dropout,
            return_sequences=return_sequences,
        ).to(DEVICE)
        bi_lstm.eval()
        output = bi_lstm(sample_input)
        assert output.shape == bi_lstm.compute_output_shape(seq_len=SEQ_LEN // 50, batch_size=BATCH_SIZE)
        # the full output sequence,
        # or the final hidden state of each direction of the last layer
        sequence, (h_n, _) = bi_lstm.lstm(sample_input)
        if return_sequences:
            assert torch.equal(output, sequence)
        else:
            assert torch.equal(output, torch.cat([h_n[-2], h_n[-1]], dim=-1))


@torch.no_grad()
def test_stacked_lstm():
    grid = itertools.product(
        [
            [IN_CHANNELS * 4],
            [IN_CHANNELS * 2, IN_CHANNELS * 4],
            [IN_CHANNELS * 2, IN_CHANNELS * 4, IN_CHANNELS * 8],
        ],  # hidden_sizes
        [True, False],  # bias
        [0.0, 0.1, 0.5],  # dropouts
        [True, False],  # bidirectional
        [True, False],  # return_sequences
    )
    sample_input = torch.randn(SEQ_LEN // 50, BATCH_SIZE, IN_CHANNELS).to(DEVICE)
    for hidden_sizes, bias, dropouts, bidirectional, return_sequences in grid:
        slstm = StackedLSTM(
            input_size=IN_CHANNELS,
            hidden_sizes=hidden_sizes,
            bias=bias,
            dropouts=dropouts,
            bidirectional=bidirectional,
            return_sequences=return_sequences,
        ).to(DEVICE)
        slstm.eval()
        output = slstm(sample_input)
        assert output.shape == slstm.compute_output_shape(seq_len=SEQ_LEN // 50, batch_size=BATCH_SIZE)
        # the full output sequence,
        # or the final hidden state of each direction of the last LSTM layer,
        # which, with one direction, is the last time step of the output sequence
        sequence, (h_n, _) = _run_lstm_layers(slstm, sample_input)
        if return_sequences:
            assert torch.equal(output, sequence)
        elif bidirectional:
            assert torch.equal(output, torch.cat([h_n[-2], h_n[-1]], dim=-1))
        else:
            assert torch.equal(output, sequence[-1])
            assert torch.equal(output, h_n[-1])

    slstm = StackedLSTM(
        input_size=IN_CHANNELS,
        hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4, IN_CHANNELS * 8],
        bias=[True, False, True],
        dropouts=[0.0, 0.2, 0.1],
    ).to(DEVICE)
    slstm.eval()
    assert slstm(sample_input).shape == slstm.compute_output_shape(seq_len=SEQ_LEN // 50, batch_size=BATCH_SIZE)

    # no LSTM layer to take the final hidden state from
    with pytest.raises(ValueError, match="hidden_sizes"):
        StackedLSTM(input_size=IN_CHANNELS, hidden_sizes=[], return_sequences=False)


@torch.no_grad()
def test_lstm_wrappers_packed_input():
    """A packed sequence is accepted for both values of `return_sequences`."""
    seq_len = SEQ_LEN // 50
    # not sorted, so that the sequences are reordered inside the packed sequence
    lengths = [seq_len // 2, seq_len, seq_len // 4]
    sample_input = torch.randn(seq_len, len(lengths), IN_CHANNELS).to(DEVICE)
    packed_input = pack_padded_sequence(sample_input, lengths, enforce_sorted=False)
    cases = [
        (BidirectionalLSTM, dict(hidden_size=IN_CHANNELS * 2), True),
        (BidirectionalLSTM, dict(hidden_size=IN_CHANNELS * 2), False),
        (StackedLSTM, dict(hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4]), True),
        (StackedLSTM, dict(hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4], bidirectional=True), False),
        (StackedLSTM, dict(hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4], bidirectional=False), False),
        (StackedLSTM, dict(hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4], dropouts=0.5, bidirectional=True), True),
        (StackedLSTM, dict(hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4], dropouts=0.5, bidirectional=True), False),
    ]  # class, keyword arguments, return_sequences
    for cls, kwargs, return_sequences in cases:
        lstm = cls(input_size=IN_CHANNELS, return_sequences=return_sequences, **kwargs).to(DEVICE)
        lstm.eval()
        output = lstm(packed_input)
        if return_sequences:
            assert isinstance(output, PackedSequence)
            sequence, out_lengths = pad_packed_sequence(output, total_length=seq_len)
            assert sequence.shape == lstm.compute_output_shape(seq_len=seq_len, batch_size=len(lengths))
            assert out_lengths.tolist() == lengths
        else:
            assert isinstance(output, torch.Tensor)
            assert output.shape == lstm.compute_output_shape(batch_size=len(lengths))
            # each sequence has the final hidden state at its own length
            for idx, length in enumerate(lengths):
                alone = lstm(sample_input[:length, idx : idx + 1])
                torch.testing.assert_close(output[idx], alone[0])

    # a padded tensor gives the state after the padding too,
    # which differs from the state at the end of a shorter sequence
    padded_input = torch.zeros_like(sample_input)
    for idx, length in enumerate(lengths):
        padded_input[:length, idx] = sample_input[:length, idx]
    for cls, kwargs, _ in cases:
        lstm = cls(input_size=IN_CHANNELS, return_sequences=False, **kwargs).to(DEVICE)
        lstm.eval()
        output = lstm(padded_input)
        for idx, length in enumerate(lengths):
            alone = lstm(sample_input[:length, idx : idx + 1])
            if length == seq_len:
                torch.testing.assert_close(output[idx], alone[0])
            else:
                assert not torch.allclose(output[idx], alone[0])

    # in training mode, the dropout between the LSTM layers is applied
    # to the data of the packed sequence, where the padding is not
    lstm = StackedLSTM(
        input_size=IN_CHANNELS,
        hidden_sizes=[IN_CHANNELS * 2, IN_CHANNELS * 4],
        dropouts=0.5,
        bidirectional=True,
        return_sequences=False,
    ).to(DEVICE)
    lstm.train()
    dropout_inputs = []
    handle = lstm.dropout_1.register_forward_pre_hook(  # type: ignore
        lambda module, args: dropout_inputs.append(tuple(args[0].shape))
    )
    output = lstm(packed_input)
    handle.remove()
    assert output.shape == lstm.compute_output_shape(batch_size=len(lengths))
    assert dropout_inputs == [(sum(lengths), 2 * IN_CHANNELS * 2)]


@torch.no_grad()
def test_lstm_final_state_sees_whole_sequence():
    """With `return_sequences` False, each direction summarizes the whole sequence."""
    seq_len = SEQ_LEN // 50
    hidden_size = IN_CHANNELS * 2
    sample_input = torch.randn(seq_len, BATCH_SIZE, IN_CHANNELS).to(DEVICE)
    # all time steps but the last change
    other_input = torch.cat([torch.randn(seq_len - 1, BATCH_SIZE, IN_CHANNELS).to(DEVICE), sample_input[-1:]], dim=0)
    for lstm in [
        BidirectionalLSTM(input_size=IN_CHANNELS, hidden_size=hidden_size, return_sequences=False),
        StackedLSTM(input_size=IN_CHANNELS, hidden_sizes=[hidden_size], bidirectional=True, return_sequences=False),
    ]:
        lstm = lstm.eval().to(DEVICE)
        output = lstm(sample_input)
        other_output = lstm(other_input)
        # the backward half is not the state after the last time step,
        # which is the same for the two inputs
        assert not torch.allclose(output[..., hidden_size:], other_output[..., hidden_size:])


@torch.no_grad()
def test_attention_with_context():
    grid = itertools.product(
        [True, False],  # bias
        [
            "glorot_uniform",
            "glorot_normal",
            "he_uniform",
            "he_normal",
            "xavier_normal",
            "xavier_uniform",
            "normal",
            "uniform",
            "orthogonal",
        ],  # initializer
    )
    for bias, initializer in grid:
        with pytest.warns(DeprecationWarning, match="`AttentionWithContext` is deprecated"):
            awc = AttentionWithContext(
                in_channels=IN_CHANNELS,
                bias=bias,
                initializer=initializer,
            ).to(DEVICE)
        awc.eval()
        assert awc(SAMPLE_INPUT).shape == awc.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)

    with pytest.warns(DeprecationWarning, match="`AttentionWithContext` is deprecated"):
        awc = AttentionWithContext(in_channels=IN_CHANNELS).to(DEVICE)
    with pytest.raises(AssertionError, match="at least one of `seq_len` and `batch_size` must be given"):
        awc.compute_output_shape(seq_len=None, batch_size=None)


@torch.no_grad()
def test_multi_head_attention():
    grid = itertools.product(
        [True, False],  # bias
        [2, 6, 12],  # num_heads
        [True, False],  # batch_first
    )
    target_seq_len = SEQ_LEN // 10
    source_seq_len = SEQ_LEN // 5
    q = torch.randn(target_seq_len, BATCH_SIZE, IN_CHANNELS).to(DEVICE)
    k, v = (torch.randn(source_seq_len, BATCH_SIZE, IN_CHANNELS).to(DEVICE) for _ in range(2))
    for bias, num_heads, batch_first in grid:
        mha = MultiHeadAttention(
            embed_dim=IN_CHANNELS,
            num_heads=num_heads,
            bias=bias,
            batch_first=batch_first,
        ).to(DEVICE)
        mha.eval()
        if batch_first:
            attn_output, attn_output_weights = mha(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        else:
            attn_output, attn_output_weights = mha(q, k, v)
        attn_output_shape, attn_output_weights_shape = mha.compute_output_shape(
            seq_len=target_seq_len, batch_size=BATCH_SIZE, source_seq_len=source_seq_len
        )
        assert attn_output.shape == attn_output_shape
        assert attn_output_weights.shape == attn_output_weights_shape
    repr(mha)


@torch.no_grad()
def test_self_attention():
    grid = itertools.product(
        [True, False],  # bias
        [2, 6, 12],  # num_heads
        [0.0, 0.1],  # dropout
        [True, False],  # batch_first
    )
    sample_input = torch.randn(SEQ_LEN // 10, BATCH_SIZE, IN_CHANNELS).to(DEVICE)
    for bias, num_heads, dropout, batch_first in grid:
        if batch_first and not bias:
            # currently, pytorch has bugs in `torch.nn.MultiheadAttention` when
            # `batch_first=True` and `bias=False`, refer to
            # https://github.com/pytorch/pytorch/issues/97128
            # TODO: remove this block when the bug is fixed
            continue
        sa = SelfAttention(
            embed_dim=IN_CHANNELS,
            num_heads=num_heads,
            bias=bias,
            dropout=dropout,
            batch_first=batch_first,
        ).to(DEVICE)
        sa.eval()
        if batch_first:
            sa_output = sa(sample_input.transpose(0, 1))
        else:
            sa_output = sa(sample_input)
        sa_output_shape = sa.compute_output_shape(seq_len=SEQ_LEN // 10, batch_size=BATCH_SIZE)
        assert sa_output.shape == sa_output_shape
    with pytest.warns(
        RuntimeWarning,
        match="`embed_dim`\\(.+\\) is not divisible by `num_heads`\\(.+\\)",
    ):
        SelfAttention(embed_dim=IN_CHANNELS, num_heads=5)

    # `kdim` and `vdim` other than `embed_dim` are dropped with a warning, not with an error
    for keyword in ["kdim", "vdim"]:
        with pytest.warns(RuntimeWarning, match=f"`{keyword}`\\(.+\\) is not equal to `embed_dim`\\(.+\\)"):
            sa = SelfAttention(embed_dim=IN_CHANNELS, num_heads=4, **{keyword: 8}).to(DEVICE)
        assert getattr(sa.mha, keyword) == IN_CHANNELS
        assert sa(sample_input).shape == sa.compute_output_shape(seq_len=SEQ_LEN // 10, batch_size=BATCH_SIZE)


@torch.no_grad()
def test_attentive_pooling():
    grid = itertools.product(
        [None, IN_CHANNELS // 2, IN_CHANNELS * 2],  # mid_channels
        ["tanh", "sigmoid", "softmax"],  # activation
        [0, 0.1, 0.5],  # dropout
    )
    for mid_channels, activation, dropout in grid:
        if activation == "softmax":
            kw_activation = dict(dim=-1)
        else:
            kw_activation = {}
        ap = AttentivePooling(
            in_channels=IN_CHANNELS,
            mid_channels=mid_channels,
            activation=activation,
            dropout=dropout,
            kw_activation=kw_activation,
        ).to(DEVICE)
        ap.eval()
        assert ap(SAMPLE_INPUT).shape == ap.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert ap.in_channels == IN_CHANNELS


@torch.no_grad()
def test_zero_padding():
    grid = itertools.product(
        [IN_CHANNELS, IN_CHANNELS * 2],  # out_channels
        ZeroPadding.__LOC__,  # loc
    )
    for out_channels, loc in grid:
        zp = ZeroPadding(
            in_channels=IN_CHANNELS,
            out_channels=out_channels,
            loc=loc,
        ).to(DEVICE)
        zp.eval()
        assert zp(SAMPLE_INPUT).shape == zp.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)

    with pytest.raises(AssertionError, match="`loc` must be in"):
        ZeroPadding(in_channels=IN_CHANNELS, out_channels=IN_CHANNELS * 2, loc="invalid")

    with pytest.raises(AssertionError, match="`out_channels` must be >= `in_channels`"):
        ZeroPadding(in_channels=IN_CHANNELS, out_channels=IN_CHANNELS // 2)


@torch.no_grad()
def test_zero_pad_1d():
    for padding in [2, [1, 1], [0, 3]]:
        zp = ZeroPad1d(padding=padding).to(DEVICE)
        zp.eval()
        assert zp(SAMPLE_INPUT).shape == zp.compute_output_shape(
            seq_len=SEQ_LEN, batch_size=BATCH_SIZE, in_channels=IN_CHANNELS
        )

    with pytest.raises(
        AssertionError,
        match="`padding` must be non-negative int or a 2-sequence of non-negative int",
    ):
        ZeroPad1d(padding=[1, 2, 3])
    with pytest.raises(
        AssertionError,
        match="`padding` must be non-negative int or a 2-sequence of non-negative int",
    ):
        ZeroPad1d(padding=-1)
    with pytest.raises(
        AssertionError,
        match="`padding` must be non-negative int or a 2-sequence of non-negative int",
    ):
        ZeroPad1d(padding=[1, 2.3])


@torch.no_grad()
def test_mlp():
    out_channels = [IN_CHANNELS * 2, IN_CHANNELS * 4, 26]  # out_channels
    grid = itertools.product(
        ["mish", "relu", "leaky", "gelu", "tanh"],  # activation
        [0, 0.1, [0.1, 0.2, 0.0]],  # dropout
        [True, False],  # bias
        [
            "xavier_uniform",
            "xavier_normal",
            "kaiming_uniform",
            "kaiming_normal",
        ],  # kernel_initializer
    )
    for activation, dropout, bias, kernel_initializer in grid:
        mlp = MLP(
            in_channels=IN_CHANNELS,
            out_channels=out_channels,
            activation=activation,
            kernel_initializer=kernel_initializer,
            bias=bias,
            dropouts=dropout,
        ).to(DEVICE)
        mlp.eval()
        assert mlp(SAMPLE_INPUT.permute(0, 2, 1)).shape == mlp.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert mlp.in_channels == IN_CHANNELS

    with pytest.raises(
        AssertionError,
        match="`out_channels` indicates `\\d+` linear layers, while `dropouts` indicates `\\d+`",
    ):
        SeqLin(
            in_channels=IN_CHANNELS,
            out_channels=[IN_CHANNELS * 2, IN_CHANNELS * 4, 26],
            dropouts=[0.1, 0.2],
        )


@torch.no_grad()
def test_attention_blocks():
    # NonLocalBlock, SEBlock, GlobalContextBlock, CBAMBlock,
    # make_attention_layer

    grid_nl = itertools.product(
        [IN_CHANNELS, IN_CHANNELS * 2],  # mid_channels
        [2, {"g": 1, "phi": 3, "theta": 2, "W": 3}],  # filter_lengths
        [1, 2],  # subsample_length
    )
    for mid_channels, filter_lengths, subsample_length in grid_nl:
        config = dict(
            mid_channels=mid_channels,
            filter_lengths=filter_lengths,
            subsample_length=subsample_length,
        )
        nl = NonLocalBlock(in_channels=IN_CHANNELS, **config).to(DEVICE)
        nl.eval()
        assert nl(SAMPLE_INPUT).shape == nl.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
        nl = make_attention_layer(IN_CHANNELS, name="non_local", **config).to(DEVICE)
        nl.eval()
        assert nl(SAMPLE_INPUT).shape == nl.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert nl.in_channels == IN_CHANNELS

    # unknown names must raise (the fallback used to be an `eval` of the
    # config-supplied name, i.e. arbitrary code execution)
    with pytest.raises(ValueError, match="Unknown attention type"):
        make_attention_layer(IN_CHANNELS, name="nonexistent_attention")
    with pytest.raises(ValueError, match="Unknown attention type"):
        make_attention_layer(IN_CHANNELS, name="__import__('os').system('true') and 'se'")

    with pytest.raises(AssertionError, match="`filter_lengths` must be an int or a dict, but got `.+`"):
        NonLocalBlock(
            in_channels=IN_CHANNELS,
            mid_channels=IN_CHANNELS * 2,
            filter_lengths=[1, 2],
            subsample_length=1,
        )
    with pytest.raises(
        AssertionError,
        match="`filter_lengths` keys must be a subset of `.+`, but got `.+`",
    ):
        NonLocalBlock(
            in_channels=IN_CHANNELS,
            mid_channels=IN_CHANNELS * 2,
            filter_lengths={"g": 1, "gamma": 3, "theta": 2, "W": 3},
            subsample_length=1,
        )

    for reduction in [2, 4, 8]:
        se = SEBlock(in_channels=IN_CHANNELS, reduction=reduction).to(DEVICE)
        se.eval()
        assert se(SAMPLE_INPUT).shape == se.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
        se = make_attention_layer(IN_CHANNELS, name="se", reduction=reduction).to(DEVICE)
        se.eval()
        assert se(SAMPLE_INPUT).shape == se.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert se.in_channels == IN_CHANNELS

    grid_gc = itertools.product(
        [4, 16],  # ratio
        [True, False],  # reduction
        GlobalContextBlock.__POOLING_TYPES__,  # pooling_type
        [["add", "mul"], ["add"], ["mul"]],  # fusion_types
    )
    sample_input = torch.randn(BATCH_SIZE, IN_CHANNELS * 16, SEQ_LEN // 8).to(DEVICE)
    for ratio, reduction, pooling_type, fusion_types in grid_gc:
        config = dict(
            ratio=ratio,
            reduction=reduction,
            pooling_type=pooling_type,
            fusion_types=fusion_types,
        )
        gc = GlobalContextBlock(in_channels=IN_CHANNELS * 16, **config).to(DEVICE)
        gc.eval()
        assert gc(sample_input).shape == gc.compute_output_shape(seq_len=SEQ_LEN // 8, batch_size=BATCH_SIZE)
        gc = make_attention_layer(IN_CHANNELS * 16, name="gc", **config).to(DEVICE)
        gc.eval()
        assert gc(sample_input).shape == gc.compute_output_shape(seq_len=SEQ_LEN // 8, batch_size=BATCH_SIZE)
    assert gc.in_channels == IN_CHANNELS * 16

    with pytest.raises(
        AssertionError,
        match="`pooling_type` should be one of `.+`, but got `.+`",
    ):
        GlobalContextBlock(
            in_channels=IN_CHANNELS * 16,
            ratio=4,
            pooling_type="max",
        )
    with pytest.raises(
        AssertionError,
        match="`fusion_types` should be a subset of `.+`, but got `.+`",
    ):
        GlobalContextBlock(
            in_channels=IN_CHANNELS * 16,
            ratio=4,
            fusion_types=["add", "mul", "div"],
        )

    grid_cbam = itertools.product(
        [4, 16],  # reduction
        ["sigmoid", "tanh"],  # gate
        [["avg", "max"], ["avg"], ["max"], ["lp", "lse"]],  # pool_types
        [True, False],  # no_spatial
    )
    sample_input = torch.randn(BATCH_SIZE, IN_CHANNELS * 16, SEQ_LEN // 8).to(DEVICE)
    for reduction, gate, pool_types, no_spatial in grid_cbam:
        config = dict(
            reduction=reduction,
            gate=gate,
            pool_types=pool_types,
            no_spatial=no_spatial,
        )
        cbam = CBAMBlock(gate_channels=IN_CHANNELS * 16, **config).to(DEVICE)
        cbam.eval()
        assert cbam(sample_input).shape == cbam.compute_output_shape(seq_len=SEQ_LEN // 8, batch_size=BATCH_SIZE)
        cbam = make_attention_layer(IN_CHANNELS * 16, name="cbam", **config).to(DEVICE)
        cbam.eval()
        assert cbam(sample_input).shape == cbam.compute_output_shape(seq_len=SEQ_LEN // 8, batch_size=BATCH_SIZE)
    assert cbam.gate_channels == IN_CHANNELS * 16
    assert cbam.in_channels == IN_CHANNELS * 16

    for attn in ["ca", "sk", "ge", "bam"]:
        with pytest.raises(NotImplementedError):
            make_attention_layer(IN_CHANNELS, name=attn)

    with pytest.raises(ValueError, match="Unknown attention type: `.+`"):
        make_attention_layer(IN_CHANNELS, name="xxx")


@torch.no_grad()
def test_crf():
    # CRF
    num_tags = 26
    sample_input = torch.randn(SEQ_LEN // 20, BATCH_SIZE, num_tags).to(DEVICE)
    labels = torch.randint(0, num_tags, (SEQ_LEN // 20, BATCH_SIZE)).to(DEVICE)
    mask = torch.randint(0, 2, (SEQ_LEN // 20, BATCH_SIZE)).to(DEVICE)
    mask[0, :] = 1
    mask = mask.bool()

    crf = CRF(num_tags=num_tags, batch_first=False).to(DEVICE)
    crf.eval()
    assert crf(sample_input).shape == crf.compute_output_shape(seq_len=SEQ_LEN // 20, batch_size=BATCH_SIZE)
    repr(crf)
    nll = crf.neg_log_likelihood(sample_input, labels)
    assert nll.shape == torch.Size([])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask)
    assert nll_1.shape == torch.Size([])
    assert nll_1 < nll
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="mean")
    assert nll_1.shape == torch.Size([])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="sum")
    assert nll_1.shape == torch.Size([])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="none")
    assert nll_1.shape == torch.Size([BATCH_SIZE])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="token_mean")
    assert nll_1.shape == torch.Size([])
    with pytest.raises(ValueError, match="`reduction` should be one of `.+`, but got `.+`"):
        crf.neg_log_likelihood(sample_input, labels, mask, reduction="max")

    sample_input = sample_input.permute(1, 0, 2)
    labels = labels.permute(1, 0)
    mask = mask.permute(1, 0)
    crf = CRF(num_tags=num_tags, batch_first=True).to(DEVICE)
    crf.eval()
    assert crf(sample_input).shape == crf.compute_output_shape(seq_len=SEQ_LEN // 20, batch_size=BATCH_SIZE)
    nll = crf.neg_log_likelihood(sample_input, labels)
    assert nll.shape == torch.Size([])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask)
    assert nll_1.shape == torch.Size([])
    assert nll_1 < nll
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="mean")
    assert nll_1.shape == torch.Size([])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="sum")
    assert nll_1.shape == torch.Size([])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="none")
    assert nll_1.shape == torch.Size([BATCH_SIZE])
    nll_1 = crf.neg_log_likelihood(sample_input, labels, mask, reduction="token_mean")
    assert nll_1.shape == torch.Size([])

    with pytest.raises(
        AssertionError,
        match="`num_tags` must be be positive, but got `.+`",
    ):
        CRF(num_tags=-1)

    # ExtendedCRF
    sample_input = torch.randn(BATCH_SIZE, SEQ_LEN // 20, IN_CHANNELS).to(DEVICE)
    for bias in [True, False]:
        crf = ExtendedCRF(in_channels=IN_CHANNELS, num_tags=num_tags, bias=bias).to(DEVICE)
        assert crf(sample_input).shape == crf.compute_output_shape(seq_len=SEQ_LEN // 20, batch_size=BATCH_SIZE)
    assert crf.in_channels == IN_CHANNELS


@torch.no_grad()
def test_s2d():
    # SpaceToDepth
    for block_size in [2, 4]:
        s2d = SpaceToDepth(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 8,
            block_size=block_size,
        ).to(DEVICE)
        s2d.eval()
        assert s2d(SAMPLE_INPUT).shape == s2d.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert s2d.in_channels == IN_CHANNELS


@torch.no_grad()
def test_mldecoder():
    # MLDecoder
    grid = itertools.product(
        [-1, 50, 200],  # num_groups
        [False],  # zsl
    )
    for num_groups, zsl in grid:
        mldecoder = MLDecoder(
            in_channels=IN_CHANNELS,
            out_channels=IN_CHANNELS * 8,
            num_groups=num_groups,
            zsl=zsl,
        ).to(DEVICE)
        mldecoder.eval()
        assert mldecoder(SAMPLE_INPUT).shape == mldecoder.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    assert mldecoder.in_channels == IN_CHANNELS

    with pytest.raises(NotImplementedError, match="Not implemented for `zsl` is `.+`"):
        MLDecoder(in_channels=IN_CHANNELS, out_channels=IN_CHANNELS * 8, zsl=True)


# @torch.no_grad()
def test_droppath():
    # DropPath
    dp = DropPath().to(DEVICE)
    dp.train()
    assert dp(SAMPLE_INPUT).shape == dp.compute_output_shape(input_shape=SAMPLE_INPUT.shape)
    repr(dp)
    dp.eval()
    out = dp(SAMPLE_INPUT)
    assert out is SAMPLE_INPUT


@torch.no_grad()
def test_ScaledDotProductAttention():
    model = _ScaledDotProductAttention()
    model.eval()
    query, key, value = [torch.randn(2, 12, 2000) for _ in range(3)]
    assert model(query, key, value).shape == torch.Size([2, 12, 2000])


# ------------------------------------------------
# value checks against plain PyTorch
#
# The tests above check the shapes of the outputs. The tests below check the
# numbers, which is where the LSTM wrappers, with `return_sequences` False,
# and the decoder of the CRF, with a mask, were wrong while the shapes were
# right.


def _batch_norm_eval(norm: torch.nn.BatchNorm1d, input: torch.Tensor) -> torch.Tensor:
    """Apply a batch normalization as it behaves in eval mode, by its formula."""
    return (input - norm.running_mean[None, :, None]) / torch.sqrt(norm.running_var[None, :, None] + norm.eps) * norm.weight[
        None, :, None
    ] + norm.bias[None, :, None]


@torch.no_grad()
def test_conv_bn_activation_values():
    """The operations run in the order of `ordering`, with the convolution asked for."""
    in_channels = IN_CHANNELS // 2
    sample_input = torch.randn(3, in_channels, 64).to(DEVICE)
    grid = itertools.product(
        [None, "cba", "cab", "bac", "bc", "acb", "ac", "bca", "c"],  # ordering
        [True, False],  # batch_norm
        ["relu", None],  # activation
        [3, 4],  # kernel_size
        [1, 2],  # stride
        [1, 2],  # dilation
        [1, 2],  # groups
        [None, 1],  # padding
    )
    for ordering, batch_norm, activation, kernel_size, stride, dilation, groups, padding in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # `ordering` adjusts itself to the other arguments
            layer = Conv_Bn_Activation(
                in_channels=in_channels,
                out_channels=8,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                batch_norm=batch_norm,
                activation=activation,
                ordering=ordering,
            ).to(DEVICE)
        layer.eval()
        expected = sample_input
        for step in layer.ordering.lower():
            if step == "c":
                conv = layer.conv1d
                expected = F.conv1d(
                    expected,
                    conv.weight,
                    conv.bias,
                    stride=conv.stride,
                    padding=conv.padding,
                    dilation=conv.dilation,
                    groups=conv.groups,
                )
                if stride == 1 and (dilation * (kernel_size - 1) + 2 * conv.padding[0]) % 2 == 1:
                    expected = F.pad(expected, (1, 0))  # one zero in front when the convolution falls one sample short
            elif step == "b":
                expected = _batch_norm_eval(layer.batch_norm, expected)
            else:
                expected = F.relu(expected)
        torch.testing.assert_close(layer(sample_input), expected)


@torch.no_grad()
def test_separable_conv_values():
    """A depthwise convolution, followed by a pointwise one."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    for kernel_size, stride, dilation, padding, depth_multiplier in itertools.product(
        [3, 4], [1, 2], [1, 2], [None, 1], [1, 2]
    ):
        layer = SeparableConv(
            in_channels=IN_CHANNELS,
            out_channels=16,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            depth_multiplier=depth_multiplier,
        ).to(DEVICE)
        layer.eval()
        depthwise, pointwise = layer.depthwise_conv, layer.pointwise_conv
        expected = F.conv1d(
            sample_input,
            depthwise.weight,
            depthwise.bias,
            stride=depthwise.stride,
            padding=depthwise.padding,
            dilation=depthwise.dilation,
            groups=depthwise.groups,
        )
        expected = F.conv1d(expected, pointwise.weight, pointwise.bias, groups=pointwise.groups)
        torch.testing.assert_close(layer(sample_input), expected)


@torch.no_grad()
def test_down_sample_values():
    """Each mode does what its name says."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    for mode in ["max", "avg", "conv", "blur", "lp"]:
        for out_channels in [None, IN_CHANNELS * 2]:
            layer = DownSample(down_scale=2, in_channels=IN_CHANNELS, out_channels=out_channels, kernel_size=2, mode=mode).to(
                DEVICE
            )
            layer.eval()
            if mode == "max":
                expected = F.max_pool1d(sample_input, 2, 2)
            elif mode == "avg":
                expected = F.avg_pool1d(sample_input, 2, 2)
            elif mode == "conv":
                conv = layer.down_sample
                expected = F.conv1d(sample_input, conv.weight, conv.bias, stride=conv.stride, groups=conv.groups)
            elif mode == "blur":
                blur = layer.down_sample[0] if out_channels is not None else layer.down_sample
                expected = F.conv1d(F.pad(sample_input, (1, 1), mode="reflect"), blur.filt, stride=2, groups=IN_CHANNELS)
            else:
                expected = F.lp_pool1d(sample_input, 2, 2, 2)
            if out_channels is not None and mode != "conv":
                conv = layer.down_sample[-1]  # the 1x1 convolution that follows the pooling
                expected = F.conv1d(expected, conv.weight, conv.bias, groups=conv.groups)
            torch.testing.assert_close(layer(sample_input), expected)


@torch.no_grad()
def test_blur_pool_values():
    """A fixed binomial filter, then every `down_scale`-th sample."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    for filt_size, down_scale, pad_type in itertools.product([1, 2, 3, 4, 5], [1, 2], ["reflect", "replicate", "zero"]):
        layer = BlurPool(down_scale=down_scale, in_channels=IN_CHANNELS, filt_size=filt_size, pad_type=pad_type).to(DEVICE)
        if filt_size == 1:
            expected = sample_input[..., ::down_scale]
        else:
            left = (filt_size - 1) // 2
            padded = (
                F.pad(sample_input, (left, filt_size - 1 - left))
                if pad_type == "zero"
                else F.pad(sample_input, (left, filt_size - 1 - left), mode=pad_type)
            )
            expected = F.conv1d(padded, layer.filt, stride=down_scale, groups=IN_CHANNELS)
        torch.testing.assert_close(layer(sample_input), expected)


@torch.no_grad()
def test_anti_alias_conv_values():
    """A stride-one convolution, followed by a BlurPool when the stride is above one."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    for kernel_size, stride in itertools.product([3, 4], [1, 2, 4]):
        layer = AntiAliasConv(IN_CHANNELS, 16, kernel_size, stride).to(DEVICE)
        layer.eval()
        conv = layer.conv
        expected = F.conv1d(
            sample_input, conv.weight, conv.bias, padding=conv.padding, dilation=conv.dilation, groups=conv.groups
        )
        if stride > 1:
            expected = F.conv1d(F.pad(expected, (1, 1), mode="reflect"), layer.aa.filt, stride=stride, groups=16)
        torch.testing.assert_close(layer(sample_input), expected)


@torch.no_grad()
def test_mlp_values():
    """Linear layers with their activation, the last activation skipped on request."""
    sample_input = torch.randn(4, 37).to(DEVICE)
    functions = {"relu": F.relu, "gelu": F.gelu, "mish": F.mish}
    for activation, skip_last_activation, bias, dropouts in itertools.product(
        ["relu", "gelu", "mish"],  # activation
        [False, True],  # skip_last_activation
        [True, False],  # bias
        [0.0, [0.1, 0.2, 0.0]],  # dropouts
    ):
        mlp = MLP(
            in_channels=37,
            out_channels=[24, 16, 5],
            activation=activation,
            bias=bias,
            dropouts=dropouts,
            skip_last_activation=skip_last_activation,
        ).to(DEVICE)
        mlp.eval()
        expected = sample_input
        linear_layers = [module for module in mlp if isinstance(module, torch.nn.Linear)]
        for idx, linear in enumerate(linear_layers):
            expected = F.linear(expected, linear.weight, linear.bias)
            if not (skip_last_activation and idx == len(linear_layers) - 1):
                expected = functions[activation](expected)
        torch.testing.assert_close(mlp(sample_input), expected)


@torch.no_grad()
def test_crf_values():
    """The score, the normalizer and the decoding agree with an enumeration of all tag sequences."""
    num_tags, seq_len, batch_size = 3, 5, 2
    lengths = [seq_len, 3]
    emissions = torch.randn(seq_len, batch_size, num_tags).to(DEVICE)
    tags = torch.randint(0, num_tags, (seq_len, batch_size)).to(DEVICE)
    mask = torch.zeros(seq_len, batch_size, dtype=torch.long).to(DEVICE)
    for idx, length in enumerate(lengths):
        mask[:length, idx] = 1
    candidates = {length: list(itertools.product(range(num_tags), repeat=length)) for length in set(lengths)}

    for batch_first in [False, True]:
        crf = CRF(num_tags=num_tags, batch_first=batch_first).to(DEVICE)
        for name in ["start_transitions", "end_transitions", "transitions"]:
            parameter = getattr(crf, name)
            parameter.copy_(torch.randn_like(parameter))

        def score(sequence, emit):
            total = crf.start_transitions[sequence[0]] + emit[0, sequence[0]]
            for i in range(1, len(sequence)):
                total = total + crf.transitions[sequence[i - 1], sequence[i]] + emit[i, sequence[i]]
            return total + crf.end_transitions[sequence[-1]]

        for with_mask in [False, True]:
            used_mask = mask if with_mask else torch.ones_like(mask)
            if batch_first:
                emissions_in, tags_in = emissions.permute(1, 0, 2), tags.permute(1, 0)
                mask_in = used_mask.T
            else:
                emissions_in, tags_in, mask_in = emissions, tags, used_mask
            effective = lengths if with_mask else [seq_len] * batch_size

            expected_scores, expected_normalizers, expected_tags = [], [], []
            for idx, length in enumerate(effective):
                scores = torch.stack([score(list(sequence), emissions[:, idx, :]) for sequence in candidates[length]])
                expected_scores.append(score(tags[:length, idx].tolist(), emissions[:, idx, :]))
                expected_normalizers.append(torch.logsumexp(scores, dim=0))
                expected_tags.append(list(candidates[length][int(scores.argmax())]))
            expected_scores, expected_normalizers = torch.stack(expected_scores), torch.stack(expected_normalizers)
            torch.testing.assert_close(crf._compute_score(emissions, tags, used_mask), expected_scores)
            torch.testing.assert_close(crf._compute_normalizer(emissions, used_mask), expected_normalizers)
            nll = crf.neg_log_likelihood(emissions_in, tags_in, mask_in if with_mask else None, reduction="none")
            torch.testing.assert_close(nll, expected_normalizers - expected_scores)

            decoded = crf(emissions_in, mask_in if with_mask else None)
            decoded = decoded.transpose(0, 1) if batch_first else decoded  # (seq_len, batch_size, num_tags)
            for idx, length in enumerate(effective):
                assert decoded[:length, idx].argmax(dim=-1).tolist() == expected_tags[idx]
                assert not decoded[length:, idx].any()  # the time steps after the end of the sequence


@torch.no_grad()
def test_extended_crf_values():
    """A projection to the tags, then the CRF decoder."""
    sample_input = torch.randn(6, 3, 16).to(DEVICE)
    for in_channels, num_tags in [(16, 16), (16, 4)]:
        layer = ExtendedCRF(in_channels=in_channels, num_tags=num_tags).to(DEVICE)
        projected = layer.proj(sample_input) if in_channels != num_tags else sample_input
        assert torch.equal(layer(sample_input), layer.crf(projected))


@torch.no_grad()
def test_attention_values():
    """Each attention block computes what it stands for."""
    batch_size, n_channels, seq_len = 3, IN_CHANNELS, 20
    sample_input = torch.randn(batch_size, n_channels, seq_len).to(DEVICE)
    channels_last = sample_input.permute(0, 2, 1)

    # squeeze and excitation: one gate per sample and channel, shared by all time steps
    layer = SEBlock(n_channels, reduction=4).to(DEVICE)
    layer.eval()
    ratio = layer(sample_input) / sample_input
    torch.testing.assert_close(ratio, ratio[:, :, :1].expand_as(ratio))

    # attentive pooling: the time steps summed with their softmax weights
    layer = AttentivePooling(n_channels).to(DEVICE)
    layer.eval()
    scores = layer.contraction(torch.tanh(layer.mid_linear(layer.dropout(channels_last)))).squeeze(-1)
    torch.testing.assert_close(layer(sample_input), (channels_last * torch.softmax(scores, dim=-1)[..., None]).sum(1))

    # CBAM: a channel gate from the average and the maximum pooling, then a spatial gate
    layer = CBAMBlock(n_channels, reduction=2).to(DEVICE)
    layer.eval()
    gate = torch.sigmoid(layer.channel_gate_mlp(sample_input.mean(-1)) + layer.channel_gate_mlp(sample_input.max(-1)[0]))
    after_channel_gate = gate[:, :, None] * sample_input
    concatenated = torch.cat(
        [after_channel_gate.max(dim=1, keepdim=True)[0], after_channel_gate.mean(dim=1, keepdim=True)], dim=1
    )
    torch.testing.assert_close(layer(sample_input), layer.spatial_gate_conv(concatenated) * after_channel_gate)

    # non-local: the input plus a transformation of the attention over the time steps
    for subsample_length in [1, 2]:
        layer = NonLocalBlock(n_channels, subsample_length=subsample_length).to(DEVICE)
        layer.eval()
        theta = layer.mid_layers["theta"](sample_input).permute(0, 2, 1)
        phi = layer.mid_layers["phi"](sample_input)
        g = layer.mid_layers["g"](sample_input).permute(0, 2, 1)
        attention = torch.softmax(torch.matmul(theta, phi), dim=-1)
        context = layer.W(torch.matmul(attention, g).permute(0, 2, 1))
        torch.testing.assert_close(layer(sample_input), sample_input + context)

    # global context: a gate or a bias per sample and channel, from the pooled context
    for pooling_type, fusion_types in itertools.product(["attn", "avg"], [["add"], ["mul"], ["add", "mul"]]):
        layer = GlobalContextBlock(n_channels, ratio=2, pooling_type=pooling_type, fusion_types=fusion_types).to(DEVICE)
        layer.eval()
        context = layer.spatial_pool(sample_input)
        expected = sample_input
        if layer.channel_mul_conv is not None:
            expected = expected * torch.sigmoid(layer.channel_mul_conv(context))
        if layer.channel_add_conv is not None:
            expected = expected + layer.channel_add_conv(context)
        torch.testing.assert_close(layer(sample_input), expected)

    # self attention: the multi-head attention of PyTorch on the projected input
    layer = SelfAttention(embed_dim=n_channels, num_heads=2).to(DEVICE)
    layer.eval()
    reference = torch.nn.MultiheadAttention(n_channels, 2).to(DEVICE)
    reference.eval()
    reference.load_state_dict(layer.mha.state_dict())
    projected = layer.project(sample_input.permute(2, 0, 1))
    torch.testing.assert_close(layer(sample_input.permute(2, 0, 1)), reference(projected, projected, projected)[0])


# ------------------------------------------------
# options that no test had run


def _constant(value):
    """An initializer that sets every weight to a constant."""

    def initialize(tensor):
        torch.nn.init.constant_(tensor, value)

    return initialize


@torch.no_grad()
def test_normalization_options():
    """The normalization named by `norm` is the one built, at the place the ordering puts it; a layer is taken as it is."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    with pytest.raises(AssertionError, match="`normalized_shape` must be specified for `LayerNorm`"):
        Bn_Activation(num_features=IN_CHANNELS, norm="layer_norm")
    with pytest.raises(ValueError, match="normalization `local_response_norm` not supported yet"):
        Bn_Activation(num_features=IN_CHANNELS, norm="local_response_norm", kw_norm={"size": IN_CHANNELS // 4})
    with pytest.raises(ValueError, match="normalization `local_response_norm` not supported yet"):
        Conv_Bn_Activation(IN_CHANNELS, 16, 5, 1, norm="local_response_norm", kw_bn={"size": IN_CHANNELS // 4})

    for norm, kw_norm, cls in [
        ("layer_norm", {"normalized_shape": 64}, torch.nn.LayerNorm),
        ("instance_norm", {}, torch.nn.InstanceNorm1d),
    ]:
        ba = Bn_Activation(num_features=IN_CHANNELS, norm=norm, kw_norm=kw_norm, activation="leaky").to(DEVICE)
        assert isinstance(ba.norm, cls)
        torch.testing.assert_close(ba(sample_input), F.leaky_relu(ba.norm(sample_input)))
        for ordering in ["cba", "bca"]:
            layer = Conv_Bn_Activation(IN_CHANNELS, 16, 5, 1, norm=norm, kw_bn=dict(kw_norm), ordering=ordering).to(DEVICE)
            assert isinstance(layer.batch_norm, cls)
            expected = sample_input
            for step in layer.ordering.lower():
                if step == "c":
                    conv = layer.conv1d
                    expected = F.conv1d(
                        expected, conv.weight, conv.bias, padding=conv.padding, dilation=conv.dilation, groups=conv.groups
                    )
                elif step == "b":
                    expected = layer.batch_norm(expected)
                else:
                    expected = F.leaky_relu(expected)
            torch.testing.assert_close(layer(sample_input), expected)

    for module in [torch.nn.GroupNorm(2, IN_CHANNELS), torch.nn.LayerNorm(64)]:
        ba = Bn_Activation(num_features=IN_CHANNELS, norm=module).to(DEVICE)
        assert ba.norm is module
    layer = Conv_Bn_Activation(IN_CHANNELS, IN_CHANNELS, 5, 1, norm=torch.nn.GroupNorm(2, IN_CHANNELS)).to(DEVICE)
    assert layer.batch_norm is not None and isinstance(layer.batch_norm, torch.nn.GroupNorm)
    layer = Conv_Bn_Activation(IN_CHANNELS, 16, 5, 1, norm=torch.nn.BatchNorm1d(16), activation="relu").to(DEVICE)
    assert isinstance(layer.batch_norm, torch.nn.BatchNorm1d)
    expected = F.relu(layer.batch_norm(F.conv1d(sample_input, layer.conv1d.weight, layer.conv1d.bias, padding=2)))
    torch.testing.assert_close(layer(sample_input), expected)


@torch.no_grad()
def test_callable_initializer():
    """A callable initializes the weights of the convolution it is given."""
    for conv_type in [None, "separable"]:
        layer = Conv_Bn_Activation(IN_CHANNELS, 16, 5, 1, kernel_initializer=_constant(0.5), conv_type=conv_type).to(DEVICE)
        convolutions = [module for module in layer.modules() if isinstance(module, torch.nn.Conv1d)]
        assert convolutions and all((conv.weight == 0.5).all() for conv in convolutions)
    sc = SeparableConv(IN_CHANNELS, 16, 5, 1, kernel_initializer=_constant(0.25)).to(DEVICE)
    assert (sc.depthwise_conv.weight == 0.25).all() and (sc.pointwise_conv.weight == 0.25).all()
    with pytest.raises(ValueError, match="initializer `.+` not supported"):
        SeparableConv(IN_CHANNELS, 16, 5, 1, kernel_initializer="no_such_initializer")


@torch.no_grad()
def test_assign_weights_lead_wise_refuses_different_blocks():
    """Blocks of a different shape are refused before any weight is copied."""
    indices = [0, 1, 2, 3, 4, 10]
    for other in [
        Conv_Bn_Activation(6, 24, 5, 1, groups=6, norm="group_norm"),  # another kernel size
        Conv_Bn_Activation(6, 24, 3, 2, groups=6, norm="group_norm"),  # another stride
        Conv_Bn_Activation(6, 24, 3, 1, groups=6, norm="group_norm", bias=False),  # no bias
        Conv_Bn_Activation(6, 24, 3, 1, groups=6, norm="group_norm", activation="relu"),  # another ordering
    ]:
        cba12 = Conv_Bn_Activation(12, 48, 3, 1, groups=12, norm="group_norm").to(DEVICE)
        weights_before = cba12.conv1d.weight.clone()
        with pytest.raises(
            ValueError,
            match="`kernel_size` of self and other should be the same|`stride` of self and other|`bias` of self and other|`ordering` of self and other",
        ):
            cba12._assign_weights_lead_wise(other.to(DEVICE), indices)
        assert torch.equal(cba12.conv1d.weight, weights_before)


@torch.no_grad()
def test_multi_conv_without_out_activation():
    """Without the output activation, the activation is left out where the ordering has it last."""
    settings = dict(in_channels=8, out_channels=[16, 16], filter_lengths=5, subsample_lengths=[1, 2], activation="relu")

    def has_activation(stack):
        return [any(isinstance(module, torch.nn.ReLU) for module in block) for block in stack]

    assert has_activation(MultiConv(**settings)) == [True, True]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the stack keeps its ordering in step with the activation
        assert has_activation(MultiConv(**settings, out_activation=False)) == [True, False]
        assert has_activation(MultiConv(**settings, ordering="bac", out_activation=False)) == [False, True]
    assert has_activation(MultiConv(**settings, ordering="bac")) == [True, True]


@torch.no_grad()
def test_branched_conv_scalar_arguments():
    """A single number stands for every branch, a sequence gives each branch its own."""
    sample_input = torch.randn(3, 8, 64).to(DEVICE)
    settings = dict(in_channels=8, out_channels=[[16, 16], [32]], groups=2)
    bc = BranchedConv(**settings, filter_lengths=5, subsample_lengths=[1, 2], dilations=3).to(DEVICE)
    bc.eval()
    convolutions = [[module.conv1d for module in branch if hasattr(module, "conv1d")] for branch in bc.branches.values()]
    assert [[(conv.kernel_size[0], conv.stride[0], conv.dilation[0]) for conv in branch] for branch in convolutions] == [
        [(5, 1, 3), (5, 1, 3)],
        [(5, 2, 3)],
    ]
    out = bc(sample_input)
    assert [tensor.shape for tensor in out] == bc.compute_output_shape(seq_len=64, batch_size=3)
    explicit = BranchedConv(**settings, filter_lengths=[5, 5], subsample_lengths=[[1, 1], 2], dilations=[3, 3]).to(DEVICE)
    explicit.load_state_dict(bc.state_dict())
    explicit.eval()
    for tensor, expected in zip(explicit(sample_input), out):
        torch.testing.assert_close(tensor, expected)


@torch.no_grad()
def test_separable_conv_receptive_field():
    sc = SeparableConv(IN_CHANNELS, IN_CHANNELS * 4, kernel_size=7, stride=2, dilation=2)
    assert sc.compute_receptive_field() == compute_receptive_field(kernel_sizes=[7, 1], strides=[2, 1], dilations=[2, 1])


@torch.no_grad()
def test_down_sample_padding():
    """`padding` pads the input of the downsampling, and the output has the length `compute_output_shape` says."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    for mode, padding, out_channels in itertools.product(["max", "avg", "lp", "conv", "blur"], [0, 1], [None, IN_CHANNELS * 2]):
        layer = DownSample(
            down_scale=2, in_channels=IN_CHANNELS, out_channels=out_channels, kernel_size=3, mode=mode, padding=padding
        ).to(DEVICE)
        layer.eval()
        out = layer(sample_input)
        assert out.shape == layer.compute_output_shape(seq_len=64, batch_size=3), (mode, padding, out_channels)
        if mode == "max":
            expected = F.max_pool1d(sample_input, 3, 2, padding)
        elif mode == "avg":
            expected = F.avg_pool1d(sample_input, 3, 2, padding)
        elif mode == "lp":
            expected = F.lp_pool1d(F.pad(sample_input, (padding, padding)), 2, 3, 2)
        elif mode == "conv":
            conv = layer.down_sample
            expected = F.conv1d(sample_input, conv.weight, conv.bias, stride=conv.stride, groups=conv.groups)
        else:
            blur = layer.down_sample[0] if out_channels is not None else layer.down_sample
            expected = F.conv1d(F.pad(sample_input, (1, 1), mode="reflect"), blur.filt, stride=2, groups=IN_CHANNELS)
        if out_channels is not None and mode != "conv":
            conv = layer.down_sample[-1]  # the 1x1 convolution that follows the pooling
            expected = F.conv1d(expected, conv.weight, conv.bias, groups=conv.groups)
        torch.testing.assert_close(
            out, expected, msg=lambda message: f"{mode}, padding={padding}, out_channels={out_channels}: {message}"
        )


@torch.no_grad()
def test_down_sample_norm():
    """`norm` is a switch, a class or a layer; the normalization follows the downsampling."""
    sample_input = torch.randn(3, IN_CHANNELS, 64).to(DEVICE)
    for out_channels in [None, IN_CHANNELS * 2]:
        built = out_channels or IN_CHANNELS
        for norm, cls in [
            (True, torch.nn.BatchNorm1d),
            (torch.nn.BatchNorm1d, torch.nn.BatchNorm1d),
            (torch.nn.InstanceNorm1d, torch.nn.InstanceNorm1d),
            (torch.nn.BatchNorm1d(built), torch.nn.BatchNorm1d),
            (torch.nn.GroupNorm(2, built), torch.nn.GroupNorm),
        ]:
            layer = DownSample(down_scale=2, in_channels=IN_CHANNELS, out_channels=out_channels, mode="max", norm=norm).to(
                DEVICE
            )
            assert isinstance(layer.batch_normalization, cls)
            if isinstance(norm, torch.nn.Module):
                assert layer.batch_normalization is norm
            else:
                assert layer.batch_normalization.num_features == built
            layer.eval()
            pooled = F.max_pool1d(sample_input, 2, 2)
            if out_channels is not None:
                conv = layer.down_sample[-1]  # the 1x1 convolution that follows the pooling
                pooled = F.conv1d(pooled, conv.weight, conv.bias, groups=conv.groups)
            torch.testing.assert_close(layer(sample_input), layer.batch_normalization(pooled))


@torch.no_grad()
def test_output_shape_without_length():
    """`compute_output_shape` answers with `None` for a length it is not given."""
    sample_input = torch.randn(2, 3, 64).to(DEVICE)
    for padding in [2, [1, 0], [0, 3]]:
        zp = ZeroPad1d(padding=padding).to(DEVICE)
        assert zp.compute_output_shape(batch_size=2, in_channels=3) == (2, 3, None)
        torch.testing.assert_close(zp(sample_input), F.pad(sample_input, tuple(zp.padding)))
    for filt_size in [1, 3]:
        bp = BlurPool(down_scale=2, in_channels=3, filt_size=filt_size).to(DEVICE)
        assert bp.compute_output_shape(batch_size=2) == (2, 3, None)
    with pytest.raises(AssertionError, match="at least one of `seq_len`, `batch_size` and `in_channels` must be provided"):
        ZeroPad1d(padding=2).compute_output_shape()


@torch.no_grad()
def test_scaled_dot_product_attention_values():
    """Where the mask is 0, a position gets no attention."""
    torch.manual_seed(0)
    query, key, value = (torch.randn(2, 5, 8).to(DEVICE) for _ in range(3))
    attention = _ScaledDotProductAttention()
    scores = query.matmul(key.transpose(-2, -1)) / math.sqrt(8)
    torch.testing.assert_close(attention(query, key, value), torch.softmax(scores, dim=-1).matmul(value))
    for mask in [
        torch.arange(5).to(DEVICE)[None, None, :] >= 2,  # the last three positions, for every query
        torch.arange(5).to(DEVICE)[None, :, None] >= 3,  # broadcast over the positions attended to
        torch.rand(2, 5, 5).to(DEVICE) > 0.5,  # position by position
    ]:
        mask = mask.long()
        torch.testing.assert_close(
            attention(query, key, value, mask), torch.softmax(scores.masked_fill(mask == 0, -1e9), dim=-1).matmul(value)
        )


@torch.no_grad()
def test_multi_head_attention_unbatched():
    """A single sample goes without the batch dimension, in and out."""
    for batch_first in [False, True]:
        mha = MultiHeadAttention(embed_dim=IN_CHANNELS, num_heads=4, batch_first=batch_first).to(DEVICE)
        mha.eval()
        query = torch.randn(7, IN_CHANNELS).to(DEVICE)
        key, value = (torch.randn(9, IN_CHANNELS).to(DEVICE) for _ in range(2))
        attn_output, attn_output_weights = mha(query, key, value)
        assert (attn_output.shape, attn_output_weights.shape) == mha.compute_output_shape(
            seq_len=7, batch_size=False, source_seq_len=9
        )


@torch.no_grad()
def test_seq_lin():
    """Linear layers with their activation and dropout as `dropouts` says, the last activation skipped on request."""
    sample_input = torch.randn(4, 37).to(DEVICE)
    seq_lin = SeqLin(
        in_channels=37,
        out_channels=[24, 16, 5],
        activation="relu",
        kernel_initializer="he_normal",
        bias=False,
        dropouts=[0.1, 0.2, 0.0],
        skip_last_activation=True,
    ).to(DEVICE)
    seq_lin.eval()
    assert [name for name, _ in seq_lin.named_children()] == [
        "lin_0",
        "act_0",
        "dropout_0",
        "lin_1",
        "act_1",
        "dropout_1",
        "lin_2",
    ]
    expected = sample_input
    for module in seq_lin:
        expected = module(expected)  # eval mode: the dropout layers do nothing
    torch.testing.assert_close(seq_lin(sample_input), expected)

    seq_lin = SeqLin(in_channels=37, out_channels=[5], dropouts=0.5).to(DEVICE)
    assert [name for name, _ in seq_lin.named_children()] == ["lin_0", "act_0", "dropout_0"]

    with pytest.raises(TypeError, match="`activation` must be a class or str, not an instance"):
        SeqLin(in_channels=37, out_channels=[5], activation=torch.nn.ReLU())
    with pytest.raises(ValueError, match="initializer `.+` not supported"):
        SeqLin(in_channels=37, out_channels=[5], kernel_initializer="no_such_initializer")


@torch.no_grad()
def test_crf_refuses_malformed_inputs():
    """Inputs that do not fit together are refused before anything is computed."""
    num_tags, seq_len, batch_size = 5, 6, 2
    emissions = torch.randn(seq_len, batch_size, num_tags).to(DEVICE)
    tags = torch.randint(0, num_tags, (seq_len, batch_size)).to(DEVICE)
    mask = torch.ones(seq_len, batch_size, dtype=torch.long).to(DEVICE)
    crf = CRF(num_tags=num_tags).to(DEVICE)
    with pytest.raises(ValueError, match="`emissions` must have dimension of 3"):
        crf(emissions[0])
    with pytest.raises(ValueError, match="expected last dimension of `emissions` is `5`"):
        crf(emissions[..., :4])
    with pytest.raises(ValueError, match="the first two dimensions of `emissions` and `tags` must match"):
        crf.neg_log_likelihood(emissions, tags[:4])
    with pytest.raises(ValueError, match="the first two dimensions of `emissions` and `mask` must match"):
        crf.neg_log_likelihood(emissions, tags, mask[:4])
    with pytest.raises(ValueError, match="mask of the first timestep must all be on"):
        crf.neg_log_likelihood(emissions, tags, torch.cat([torch.zeros_like(mask[:1]), mask[1:]]))
    crf = CRF(num_tags=num_tags, batch_first=True).to(DEVICE)
    with pytest.raises(ValueError, match="mask of the first timestep must all be on"):
        crf.neg_log_likelihood(
            emissions.permute(1, 0, 2),
            tags.permute(1, 0),
            torch.cat([torch.zeros_like(mask[:1]), mask[1:]]).permute(1, 0),
        )


@torch.no_grad()
def test_space_to_depth_values():
    """Without a convolution to follow, the output is the input rearranged."""
    sample_input = torch.randn(2, 3, 100).to(DEVICE)
    s2d = SpaceToDepth(in_channels=3, out_channels=12, block_size=4).to(DEVICE)
    assert s2d.out_conv is None
    out = s2d(sample_input)
    assert out.shape == s2d.compute_output_shape(seq_len=100, batch_size=2)
    kept = sample_input[..., : 100 // 4 * 4]
    for offset in range(4):
        torch.testing.assert_close(out[:, offset * 3 : (offset + 1) * 3], kept[..., offset::4])


def test_conv_block_keeps_the_length():
    """With "same" padding and stride 1, the block has the length of its input, whatever the kernel size, the dilation and the ordering."""
    for ordering in ["cba", "cb", "ca", "cab", "bac", "bc", "acb", "ac", "bca", "c"]:
        for kernel_size in [2, 3, 4]:
            for dilation in [1, 2, 3, 4]:
                for seq_len in [100, 101]:
                    block = Conv_Bn_Activation(
                        in_channels=IN_CHANNELS,
                        out_channels=IN_CHANNELS * 2,
                        kernel_size=kernel_size,
                        stride=1,
                        dilation=dilation,
                        norm=True,
                        activation=None if ordering == "c" else "relu",
                        ordering=ordering,
                    )
                    output = block(torch.randn(2, IN_CHANNELS, seq_len))
                    assert output.shape[-1] == seq_len, (ordering, kernel_size, dilation, seq_len)
                    assert list(block.compute_output_shape(seq_len=seq_len, batch_size=2)) == list(output.shape)
    # a padding given in place of the "same" padding keeps its offset from the length of the input even
    seq_len = 100
    for padding, dilation, expected in [(0, 1, seq_len), (2, 2, seq_len + 2), (2, 1, seq_len + 4)]:
        block = Conv_Bn_Activation(
            in_channels=IN_CHANNELS, out_channels=IN_CHANNELS, kernel_size=2, stride=1, padding=padding, dilation=dilation
        )
        assert block(torch.randn(2, IN_CHANNELS, seq_len)).shape[-1] == expected, (padding, dilation)


def test_se_block_initializer():
    """`kernel_initializer` reaches the linear layers of the squeeze-and-excitation block."""
    in_channels = 64  # more than the reduction ratio of 16, so that the hidden layer is not empty
    torch.manual_seed(0)
    layers = list(SEBlock(in_channels).fc[0])
    torch.manual_seed(0)
    initialized_layers = list(SEBlock(in_channels, kernel_initializer="he_normal").fc[0])
    n_linear = 0
    for layer, initialized_layer in zip(layers, initialized_layers):
        if isinstance(layer, torch.nn.Linear):
            assert not torch.allclose(layer.weight, initialized_layer.weight)
            n_linear += 1
    assert n_linear == 2
