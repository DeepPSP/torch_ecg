""" """

import pytest
import torch

from torch_ecg.utils.utils_signal_t import Spectrogram, normalize, resample


def test_normalize():
    b, l, s = 2, 12, 20
    nm_sig = normalize(torch.randn(b, l, s), method="min-max", inplace=True)
    for shape in [
        (b,),
        (l,),
        (b, 1),
        (b, l),
        (l, 1),
        (1, l),
        (b, 1, 1),
        (b, l, 1),
        (1, l, 1),
    ]:
        nm_sig = normalize(
            torch.randn(b, l, s),
            per_channel=True,
            mean=torch.rand(*shape),
            std=torch.rand(*shape),
        )
    for shape in [(b,), (b, 1), (b, 1, 1)]:
        nm_sig = normalize(
            torch.randn(b, l, s),
            method="naive",
            per_channel=False,
            mean=torch.rand(*shape),
        )
    for shape in [(l,), (l, 1), (1, l)]:
        nm_sig = normalize(torch.randn(l, s), per_channel=True, mean=torch.rand(*shape))

    with pytest.raises(
        AssertionError,
        match="method `not-supported` not supported, choose from 'z-score', 'naive', 'min-max'",
    ):
        nm_sig = normalize(torch.randn(b, l, s), method="not-supported")
    with pytest.raises(AssertionError, match="standard deviation should be positive"):
        nm_sig = normalize(torch.randn(b, l, s), std=0)
    with pytest.raises(AssertionError, match="standard deviations should all be positive"):
        nm_sig = normalize(
            torch.randn(b, l, s),
            std=torch.zeros(
                b,
            ),
        )
    with pytest.raises(
        AssertionError,
        match=(
            "if `per_channel` is False, `std` and `mean` should be scalars, "
            "or of shape \\(batch, 1\\), or \\(batch, 1, 1\\), or \\(1,\\)"
        ),
    ):
        nm_sig = normalize(torch.randn(b, l, s), per_channel=False, std=torch.rand(b, l))
    with pytest.raises(ValueError, match="shape of `sig` = .+ and `std` = .+ mismatch"):
        nm_sig = normalize(torch.randn(b, l, s), std=torch.rand(b, l, s), per_channel=True)
    with pytest.raises(ValueError, match="shape of `sig` = .+ and `mean` = .+ mismatch"):
        nm_sig = normalize(torch.randn(b, l, s), mean=torch.rand(b, l, s), per_channel=True)


# `torch.uint16`, `torch.uint32` and `torch.uint64` exist since torch 2.3
_INTEGER_DTYPES = [
    (torch.bool, torch.float32),
    (torch.uint8, torch.float32),
    (torch.int8, torch.float32),
    (torch.int16, torch.float32),
    (torch.int32, torch.float64),
    (torch.int64, torch.float64),
] + [
    (dtype, expected_dtype)
    for dtype, expected_dtype in [
        (getattr(torch, "uint16", None), torch.float32),
        (getattr(torch, "uint32", None), torch.float64),
        (getattr(torch, "uint64", None), torch.float64),
    ]
    if dtype is not None
]


@pytest.mark.parametrize("dtype, expected_dtype", _INTEGER_DTYPES)
@pytest.mark.parametrize("inplace", [True, False])
def test_normalize_integer_dtypes(dtype, expected_dtype, inplace):
    """An integer or boolean tensor is converted to floating-point first, as an array is by `normalize` of `utils_signal`.

    The tensor given cannot hold the result: it is left as it is, whatever `inplace` says.
    """
    for shape in [(12, 200), (2, 12, 200)]:
        torch.manual_seed(0)
        if dtype is torch.bool:
            sig = torch.rand(shape) > 0.5
        else:
            # the values are drawn as int64 and cast, which works for every integer dtype
            sig = torch.randint(0, min(torch.iinfo(dtype).max, 1000) + 1, shape).to(dtype)
        original = sig.clone()
        for method in ["naive", "min-max", "z-score"]:
            for per_channel in [False, True]:
                if method == "min-max":
                    mean, std = 0.0, 1.0
                elif per_channel:
                    # fractional, one for each lead
                    mean, std = [0.5] * shape[-2], [2.5] * shape[-2]
                else:
                    mean, std = 0.5, 2.5
                kwargs = dict(method=method, mean=mean, std=std, per_channel=per_channel, inplace=inplace)
                out = normalize(sig, **kwargs)
                # a new oracle each time, as `inplace` acts on it
                expected = normalize(sig.to(torch.float64), **kwargs)
                assert out.dtype == expected_dtype
                assert out.shape == expected.shape
                torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5, check_dtype=False)
                assert torch.equal(sig, original)

    # floating-point tensors keep their dtype
    for dtype in [torch.float16, torch.float32, torch.float64]:
        assert normalize(torch.randn(2, 12, 20).to(dtype), method="min-max").dtype == dtype


@pytest.mark.parametrize("per_channel", [False, True])
def test_normalize_scalar_tensor(per_channel):
    """A scalar tensor for `mean` or `std` is a scalar, as the table of the shapes says, and a gradient reaches it."""
    torch.manual_seed(0)
    for shape in [(12, 200), (2, 12, 200)]:
        for method in ["naive", "z-score"]:
            for mean, std in [(torch.tensor(0.5), 2.5), (0.5, torch.tensor(2.5)), (torch.tensor(0.5), torch.tensor(2.5))]:
                sig = torch.randn(shape)
                out = normalize(sig.clone(), method=method, mean=mean, std=std, per_channel=per_channel)
                expected = normalize(sig, method=method, mean=0.5, std=2.5, per_channel=per_channel)
                torch.testing.assert_close(out, expected)
                if method == "z-score":
                    # each part that is normalized has the mean and the standard deviation given
                    dims = (-1,) if per_channel else (-1, -2)
                    assert torch.allclose(out.mean(dim=dims), torch.full(out.mean(dim=dims).shape, 0.5), atol=1e-5)
                    assert torch.allclose(out.std(dim=dims), torch.full(out.std(dim=dims).shape, 2.5), atol=1e-4)

    # a scalar tensor keeps its gradient, as a tensor of the shape (batch,) does
    for method in ["naive", "z-score"]:
        sig = torch.randn(2, 12, 20)
        results = []
        for make in (
            lambda value: torch.tensor(value, requires_grad=True),
            lambda value: torch.full((2,), value, requires_grad=True),
        ):
            mean, std = make(0.5), make(2.5)
            out = normalize(sig.clone(), method=method, mean=mean, std=std, per_channel=per_channel)
            out.sum().backward()
            results.append((out.detach(), std.grad.sum(), mean.grad.sum()))
        for got, expected in zip(results[0], results[1]):
            torch.testing.assert_close(got, expected)
    with pytest.raises(AssertionError, match="standard deviations should all be positive"):
        normalize(torch.randn(2, 12, 20), std=torch.tensor(0.0))


def test_resample():
    sig = torch.randn(2, 12, 2000)

    assert resample(sig, fs=200, dst_fs=500).shape == (2, 12, 5000)
    assert resample(sig, fs=500, dst_fs=250).shape == (2, 12, 1000)
    assert resample(sig, siglen=5000, inplace=True).shape == (2, 12, 5000)
    assert resample(sig[0], siglen=500).shape == (12, 500)

    with pytest.raises(AssertionError, match="one and only one of `dst_fs` and `siglen` should be set"):
        resample(sig, dst_fs=500, siglen=1000)
    with pytest.raises(AssertionError, match="if `dst_fs` is set, `fs` should also be set"):
        resample(sig, dst_fs=500)


def test_spectrogram():
    waveform = torch.randn(32, 2000)  # (batch, length)
    n_bins = 224
    win_length = 25
    hop_length = 13
    config = dict(
        n_fft=(n_bins - 1) * 2,
        win_length=win_length,
        hop_length=hop_length,
    )
    transform = Spectrogram(**config)
    spec = transform(waveform)
    assert spec.shape == (32, n_bins, 154)
    config["power"] = 1.0
    config["pad"] = 16
    transform = Spectrogram(**config)
    spec = transform(waveform)
    assert spec.shape == (32, n_bins, 157)

    with pytest.warns(
        RuntimeWarning,
        match="The use of pseudo complex type in spectrogram is now deprecated",
    ):
        new_config = config.copy()
        new_config["power"] = None
        new_config["return_complex"] = False
        transform = Spectrogram(**new_config)
        spec = transform(waveform)
