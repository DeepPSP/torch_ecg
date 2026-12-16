"""
test of the classes from models._nets.py

TODO: add more test for error raising
"""

import functools
import inspect
import itertools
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
        # [0, 1, 2],  # padding
        [0],  # padding, TODO: test padding other than 0
    )
    for down_scale, mode, norm, kernel_size, out_channels, padding in grid:
        # print(down_scale, mode, norm, kernel_size, out_channels)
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
                if stride == 1 and kernel_size % 2 == 0 and layer.ordering.lower() != "c":
                    expected = F.pad(expected, (1, 0))  # the layer pads an even kernel back, except for the ordering "c"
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
