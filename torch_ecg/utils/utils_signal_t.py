"""
utilities for signal processing on PyTorch tensors

"""

import warnings
from typing import Callable, Iterable, Literal, Optional, Union

import torch

__all__ = [
    "normalize",
    "resample",
    "bandpass_filter",
    "baseline_removal",
]


def normalize(
    sig: torch.Tensor,
    method: Literal["z-score", "naive", "min-max"] = "z-score",
    mean: Union[int, float, Iterable[Union[int, float]]] = 0.0,
    std: Union[int, float, Iterable[Union[int, float]]] = 1.0,
    per_channel: bool = False,
    inplace: bool = True,
) -> torch.Tensor:
    r"""
    Perform z-score normalization on :attr:`sig`,
    to make it has fixed mean and standard deviation,
    or perform min-max normalization on :attr:`sig`,
    or normalize :attr:`sig` using :attr:`mean` and :attr:`std`
    via :math:`(sig - mean) / std`.
    More precisely,

    .. math::

        \begin{align*}
        \text{Min-Max normalization:}\quad & \frac{sig - \min(sig)}{\max(sig) - \min(sig)} \\
        \text{Naive normalization:}\quad & \frac{sig - m}{s} \\
        \text{Z-score normalization:}\quad & \left(\frac{sig - mean(sig)}{std(sig)}\right) \cdot s + m
        \end{align*}

    Parameters
    ----------
    sig : torch.Tensor
        Signal to be normalized, assumed to have shape ``(..., n_leads, siglen)``.
        An integer or boolean tensor is converted to a floating-point dtype
        first, as ``normalize`` of ``torch_ecg.utils.utils_signal`` converts
        an array: ``torch.float32``, or ``torch.float64`` for ``torch.int32``,
        ``torch.int64``, ``torch.uint32`` and ``torch.uint64``, whose values
        a ``torch.float32`` cannot all hold. The result is then a new tensor,
        whatever `inplace` says.

        .. versionchanged:: 0.0.34

            An integer or boolean tensor used to raise ``RuntimeError``
            with a message about casting the result.

    method : {"z-score", "min-max", "naive"}, default "z-score"
        Normalization method, case insensitive.
    mean : int or float or array_like, default 0.0
        Mean value of the normalized signal,
        or mean values for each lead of the normalized signal, if `method` is "z-score";
        mean values to be subtracted from the original signal, if `method` is "naive".
        Useless if `method` is "min-max".

        .. versionchanged:: 0.0.34

            A scalar tensor is accepted, for `mean` as for `std`, as the
            table of the shapes says, and a gradient reaches it, as to a
            tensor of any other shape. It used to raise ``ValueError``
            about the shape.

    std : int or float or array_like, default 1.0
        Standard deviation of the normalized signal,
        or standard deviations for each lead of the normalized signal, if `method` is "z-score";
        or std to be divided from the original signal, if `method` is "naive".
        Useless if `method` is "min-max".
    per_channel : bool, default False
        If True, normalization will be done per channel, not strictly required per channel;
        if False, normalization will be done per sample, strictly required per sample.
    inplace : bool, default True
        If True, normalization will be done inplace (on `sig`), unless
        `sig` is an integer or boolean tensor, which is converted first.

    Returns
    -------
    sig : torch.Tensor
        The normalized signal

    NOTE
    ----
    In cases where normalization is infeasible (``std = 0``),
    only the mean value will be shifted

    feasible shapes of :attr:`sig` and :attr:`std`, :attr:`mean` are as follows

    +----------------------+---------------------+----------------------------------------------------------------------------+
    | shape of :attr:`sig` | :attr:`per_channel` | shape of :attr:`std` or :attr:`mean`                                       |
    +======================+=====================+============================================================================+
    |    (b,l,s)           |     False           | scalar, (b,), (b,1), (b,1,1)                                               |
    +----------------------+---------------------+----------------------------------------------------------------------------+
    |    (b,l,s)           |     True            | scalar, (b,), (l,), (b,1), (b,l), (l,1), (1,l), (b,1,1), (b,l,1), (1,l,1,) |
    +----------------------+---------------------+----------------------------------------------------------------------------+
    |    (l,s)             |     False           | scalar                                                                     |
    +----------------------+---------------------+----------------------------------------------------------------------------+
    |    (l,s)             |     True            | scalar, (l,), (l,1), (1,l)                                                 |
    +----------------------+---------------------+----------------------------------------------------------------------------+

    :attr:`scalar` includes native scalar or scalar tensor. One can check by

    .. code-block:: python

        (b, l, s) = 2, 12, 20
        for shape in [(b,), (l,), (b,1), (b,l), (l,1), (1,l), (b,1,1), (b,l,1), (1,l,1,)]:
            nm_sig = normalize(torch.randn(b,l,s), per_channel=True, mean=torch.rand(*shape))
        for shape in [(b,), (b,1), (b,1,1)]:
            nm_sig = normalize(torch.randn(b,l,s), per_channel=False, mean=torch.rand(*shape))
        for shape in [(l,), (l,1), (1,l)]:
            nm_sig = normalize(torch.randn(l,s), per_channel=True, mean=torch.rand(*shape))

    """
    _method = method.lower()
    assert _method in [
        "z-score",
        "naive",
        "min-max",
    ], f"method `{method}` not supported, choose from 'z-score', 'naive', 'min-max'"
    ori_shape = sig.shape
    if sig.is_floating_point() or sig.is_complex():
        if not inplace:
            sig = sig.clone()
    else:
        # an integer or boolean tensor cannot hold the result in place: it is
        # converted first, as `normalize` of `utils_signal` converts an array,
        # and the result is a new tensor whatever `inplace` says.
        # `torch.float32` holds an integer of a magnitude up to 2**24 exactly,
        # so only the wider dtypes get `torch.float64`
        if sig.dtype is torch.bool:
            sig = sig.to(torch.float32)
        else:
            info = torch.iinfo(sig.dtype)
            sig = sig.to(torch.float64 if max(info.max, -info.min) > 2**24 else torch.float32)
    n_leads, siglen = sig.shape[-2:]
    sig = sig.reshape((-1, n_leads, siglen))  # add batch dim if necessary
    bs = sig.shape[0]
    device = sig.device
    dtype = sig.dtype
    if isinstance(std, torch.Tensor) and std.ndim == 0:
        # a scalar tensor is a scalar, as the table of the shapes says, and
        # it stays a tensor, so that a gradient reaches it
        std = std.reshape(1, 1, 1).expand(sig.shape[0], 1, 1)
    if isinstance(std, (int, float)):
        assert std > 0, "standard deviation should be positive"
        _std = torch.full((sig.shape[0], 1, 1), std, dtype=dtype, device=device)
    else:
        _std = torch.as_tensor(std, dtype=dtype, device=device)
        assert (_std > 0).all(), "standard deviations should all be positive"
        if _std.shape in [(bs, n_leads, 1), (bs, 1, 1), (bs, n_leads), (bs, 1), (bs,)]:
            # of shape (batch, n_leads, 1), or (batch, 1, 1), or (batch, n_leads,), or (batch, 1), or (batch,)
            _std = _std.view((sig.shape[0], -1, 1))
        elif _std.shape in [(n_leads, 1), (n_leads,), (1, n_leads), (1, n_leads, 1)]:
            # of shape (n_leads, 1), or (n_leads,), or (1, n_leads), or (1, n_leads, 1)
            _std = _std.view((-1, sig.shape[1], 1))
        else:
            raise ValueError(f"shape of `sig` = {sig.shape} and `std` = {_std.shape} mismatch")
    if isinstance(mean, torch.Tensor) and mean.ndim == 0:
        mean = mean.reshape(1, 1, 1).expand(sig.shape[0], 1, 1)
    if isinstance(mean, (int, float)):
        _mean = torch.full((sig.shape[0], 1, 1), mean, dtype=dtype, device=device)
    else:
        _mean = torch.as_tensor(mean, dtype=dtype, device=device)
        if _mean.shape in [(bs, n_leads, 1), (bs, 1, 1), (bs, n_leads), (bs, 1), (bs,)]:
            # of shape (batch, n_leads, 1), or (batch, 1, 1), or (batch, n_leads,), or (batch, 1), or (batch,)
            _mean = _mean.view((sig.shape[0], -1, 1))
        elif _mean.shape in [(n_leads, 1), (n_leads,), (1, n_leads), (1, n_leads, 1)]:
            # of shape (n_leads, 1), or (n_leads,), or (1, n_leads), or (1, n_leads, 1)
            _mean = _mean.view((-1, sig.shape[1], 1))
        else:
            raise ValueError(f"shape of `sig` = {sig.shape} and `mean` = {_mean.shape} mismatch")

    if not per_channel:
        assert _std.shape[1] == 1 and _mean.shape[1] == 1, (
            "if `per_channel` is False, `std` and `mean` should be scalars, "
            "or of shape (batch, 1), or (batch, 1, 1), or (1,)"
        )

    # print(f"sig.shape = {sig.shape}, _mean.shape = {_mean.shape}, _std.shape = {_std.shape}")

    if _method == "naive":
        sig = sig.sub_(_mean).div_(_std)
        return sig

    eps = 1e-7  # to avoid dividing by zero
    if not per_channel:
        options = dict(dim=(-1, -2), keepdims=True)
    else:
        options = dict(dim=-1, keepdims=True)

    if _method == "z-score":
        ori_mean, ori_std = sig.mean(**options), sig.std(**options).add_(eps)
        sig = sig.sub_(ori_mean).div_(ori_std).mul_(_std).add_(_mean).reshape(ori_shape)
    elif _method == "min-max":
        ori_min, ori_max = sig.amin(**options), sig.amax(**options)
        sig = sig.sub_(ori_min).div_(ori_max.sub(ori_min).add(eps)).reshape(ori_shape)
    return sig


def resample(
    sig: torch.Tensor,
    fs: Optional[int] = None,
    dst_fs: Optional[int] = None,
    siglen: Optional[int] = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Resample signal tensors to a new sampling frequency
    or a new signal length.

    Parameters
    ----------
    sig : torch.Tensor
        Signal to be normalized,
        assumed to have shape ``(..., n_leads, siglen)``.
    fs : int, optional
        Sampling frequency of the source signal to be resampled.
    dst_fs : int, optional
        Sampling frequency of the resampled signal.
    siglen : int, optional
        Number of samples in the resampled signal.
        NOTE that one of only one of `dst_fs` (with `fs`)
        and `siglen` should be set.
    inplace : bool, default False
        Whether to perform the operation in-place or not.

    Returns
    -------
    torch.Tensor
        The resampled signal, of shape ``(..., n_leads, siglen)``.

    """
    assert sum([bool(dst_fs), bool(siglen)]) == 1, "one and only one of `dst_fs` and `siglen` should be set"
    if dst_fs is not None:
        assert fs is not None, "if `dst_fs` is set, `fs` should also be set"
        scale_factor = dst_fs / fs
    else:
        scale_factor = None
    recompute_scale_factor = True if siglen is None else None
    if not inplace:
        sig = sig.clone()
    if sig.ndim == 2:
        sig = torch.nn.functional.interpolate(
            sig.unsqueeze(0),
            size=siglen,
            scale_factor=scale_factor,
            mode="linear",
            align_corners=True,
            recompute_scale_factor=recompute_scale_factor,
        ).squeeze(0)
    else:
        sig = torch.nn.functional.interpolate(
            sig,
            size=siglen,
            scale_factor=scale_factor,
            mode="linear",
            align_corners=True,
            recompute_scale_factor=recompute_scale_factor,
        )

    return sig


def spectrogram(
    waveform: torch.Tensor,
    pad: int,
    window: torch.Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
    power: Optional[float],
    normalized: bool,
    center: bool = True,
    pad_mode: str = "reflect",
    onesided: bool = True,
    return_complex: bool = True,
) -> torch.Tensor:
    """Create a spectrogram or a batch of spectrograms from a raw signal.

    The spectrogram can be either magnitude-only or complex.
    This function is borrowed from ``torchaudio.functional.spectrogram``.

    Parameters
    ----------
    waveform : torch.Tensor
        Tensor of dimension ``(..., time)``.
    pad : int
        Two sided padding of signal.
    window : torch.Tensor
        Window tensor that is applied/multiplied to each frame/window.
    n_fft : int
        Size of FFT.
    hop_length : int
        Length of hop between STFT windows.
    win_length : int
        Window size.
    power : float, optional
        Exponent for the magnitude spectrogram,
        (must be > 0) e.g., 1 for energy, 2 for power, etc.
        If None, then the complex spectrum is returned instead.
    normalized : bool
        Whether to normalize by magnitude after stft.
    center : bool, default True
        Whether to pad :attr:`waveform` on both sides so
        that the :math:`t`-th frame is centered at time
        :math:`t \\times \\text{hop\\_length}`.
    pad_mode : str, default "reflect"
        Controls the padding method used when
        :attr:`center` is ``True``.
    onesided : bool, default True
        Controls whether to return half of results to avoid redundancy.
    return_complex : bool, default True
        Indicates whether the resulting complex-valued Tensor should be represented with
        native complex dtype, such as :class:`torch.cfloat` and :class:`torch.cdouble`,
        or real dtype mimicking complex value with an extra dimension for real
        and imaginary parts. (See also :func:`torch.view_as_real`.)
        This argument is only effective when ``power=None``. It is ignored for
        cases where ``power`` is a number as in those cases, the returned tensor is
        power spectrogram, which is a real-valued tensor.

    Returns
    -------
    torch.Tensor
        Dimension `(..., freq, time)`, where ``freq`` is
        ``n_fft // 2 + 1`` and ``n_fft`` is the number of
        Fourier bins, and time is the number of window hops (n_frame).

    """
    if power is None and not return_complex:
        warnings.warn(
            "The use of pseudo complex type in spectrogram is now deprecated."
            "Please migrate to native complex type by providing `return_complex=True`. "
            "Please refer to https://github.com/pytorch/audio/issues/1337 "
            "for more details about torchaudio's plan to migrate to native complex type.",
            RuntimeWarning,
        )

    if pad > 0:
        # TODO add "with torch.no_grad():" back when JIT supports it
        waveform = torch.nn.functional.pad(waveform, (pad, pad), "constant")

    # pack batch
    shape = waveform.size()
    waveform = waveform.reshape(-1, shape[-1])

    # default values are consistent with librosa.core.spectrum._spectrogram
    spec_f = torch.stft(
        input=waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=center,
        pad_mode=pad_mode,
        normalized=False,
        onesided=onesided,
        return_complex=True,
    )

    # unpack batch
    spec_f = spec_f.reshape(shape[:-1] + spec_f.shape[-2:])

    if normalized:
        spec_f /= window.pow(2.0).sum().sqrt()
    if power is not None:
        if power == 1.0:
            return spec_f.abs()
        return spec_f.abs().pow(power)
    if not return_complex:
        return torch.view_as_real(spec_f)
    return spec_f


class Spectrogram(torch.nn.Module):
    """Create a spectrogram from a signal.

    This class is borrowed from ``torchaudio.transforms.Spectrogram``.

    Parameters
    ----------
    n_fft : int, default 400
        Size of FFT, creates ``n_fft // 2 + 1`` bins.
    win_length : int, optional
        Window size. (Default: ``n_fft``)
    hop_length : int, optional
        Length of hop between STFT windows. (Default: ``win_length // 2``)
    pad : int, optional
        Two sided padding of signal. (Default: ``0``)
    window_fn : callable, optional
        A function to create a window tensor
        that is applied/multiplied to each frame/window. (Default: ``torch.hann_window``)
    power : float, optional
        Exponent for the magnitude spectrogram,
        (must be > 0) e.g., 1 for energy, 2 for power, etc.
        If None, then the complex spectrum is returned instead. (Default: ``2``)
    normalized : bool, optional
        Whether to normalize by magnitude after stft. (Default: ``False``)
    wkwargs : dict, optional
        Arguments for window function. (Default: ``None``)
    center : bool, optional
        Whether to pad :attr:`waveform` on both sides so
        that the :math:`t`-th frame is centered at time :math:`t \\times \\text{hop\\_length}`.
        (Default: ``True``)
    pad_mode : str, optional
        Controls the padding method used when
        :attr:`center` is ``True``. (Default: ``"reflect"``)
    onesided : bool, optional
        Controls whether to return half of results to avoid redundancy (Default: ``True``)
    return_complex : bool, optional
        Indicates whether the resulting complex-valued Tensor should be represented with
        native complex dtype, such as `torch.cfloat` and `torch.cdouble`, or real dtype
        mimicking complex value with an extra dimension for real and imaginary parts.
        (See also ``torch.view_as_real``.)
        This argument is only effective when ``power=None``. It is ignored for
        cases where ``power`` is a number as in those cases, the returned tensor is
        power spectrogram, which is a real-valued tensor.

    """

    __constants__ = ["n_fft", "win_length", "hop_length", "pad", "power", "normalized"]

    def __init__(
        self,
        n_fft: int = 400,
        win_length: Optional[int] = None,
        hop_length: Optional[int] = None,
        pad: int = 0,
        window_fn: Callable[..., torch.Tensor] = torch.hann_window,
        power: Optional[float] = 2.0,
        normalized: bool = False,
        wkwargs: Optional[dict] = None,
        center: bool = True,
        pad_mode: str = "reflect",
        onesided: bool = True,
        return_complex: bool = True,
    ) -> None:
        super(Spectrogram, self).__init__()
        self.n_fft = n_fft
        # number of FFT bins. the returned STFT result will have n_fft // 2 + 1
        # number of frequencies due to onesided=True in torch.stft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length if hop_length is not None else self.win_length // 2
        window = window_fn(self.win_length) if wkwargs is None else window_fn(self.win_length, **wkwargs)
        self.register_buffer("window", window)
        self.pad = pad
        self.power = power
        self.normalized = normalized
        self.center = center
        self.pad_mode = pad_mode
        self.onesided = onesided
        self.return_complex = return_complex

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Forward pass for computing spectrogram.

        Parameters
        ----------
        waveform : torch.Tensor
            Tensor of dimension ``(..., time)``.

        Returns
        -------
        torch.Tensor
            Dimension ``(..., freq, time)``, where ``freq`` is
            ``n_fft // 2 + 1`` where ``n_fft`` is the number of
            Fourier bins, and time is the number of window hops (n_frame).

        """
        return spectrogram(
            waveform,
            self.pad,
            self.window,
            self.n_fft,
            self.hop_length,
            self.win_length,
            self.power,
            self.normalized,
            self.center,
            self.pad_mode,
            self.onesided,
            self.return_complex,
        )


def bandpass_filter(
    sig: torch.Tensor,
    fs: Union[int, float],
    lowcut: Optional[Union[int, float]] = None,
    highcut: Optional[Union[int, float]] = None,
) -> torch.Tensor:
    """Zero-phase bandpass filter using FFT.

    Parameters
    ----------
    sig : torch.Tensor
        Signal to be filtered, assumed to have shape ``(..., n_leads, siglen)``.
    fs : int or float
        Sampling frequency of the signal.
    lowcut : int or float, optional
        Low cutoff frequency.
    highcut : int or float, optional
        High cutoff frequency.

    Returns
    -------
    torch.Tensor
        The filtered signal.

    """
    if not isinstance(fs, (int, float)) or fs <= 0:
        raise ValueError(f"fs must be a positive real number, got {fs!r}")
    nyquist = fs / 2.0
    # normalize cutoff frequencies, clipping/disabling values at invalid boundaries
    effective_lowcut = lowcut
    effective_highcut = highcut
    if effective_lowcut is not None:
        if effective_lowcut <= 0:
            warnings.warn(
                "lowcut <= 0 in bandpass_filter; disabling high-pass side.",
                RuntimeWarning,
            )
            effective_lowcut = None
        elif effective_lowcut >= nyquist:
            raise ValueError(
                f"lowcut must be less than Nyquist frequency (fs/2={nyquist}), " f"got lowcut={effective_lowcut!r}"
            )
    if effective_highcut is not None:
        if effective_highcut >= nyquist:
            warnings.warn(
                "highcut >= Nyquist frequency in bandpass_filter; disabling low-pass side.",
                RuntimeWarning,
            )
            effective_highcut = None
        elif effective_highcut <= 0:
            raise ValueError(f"highcut must be positive, got highcut={effective_highcut!r}")
    if effective_lowcut is not None and effective_highcut is not None:
        if effective_lowcut >= effective_highcut:
            raise ValueError(
                f"lowcut must be less than highcut for bandpass_filter, "
                f"got lowcut={effective_lowcut!r}, highcut={effective_highcut!r}"
            )
    if effective_lowcut is None and effective_highcut is None:
        return sig

    n = sig.shape[-1]
    # frequency bins
    freqs = torch.fft.rfftfreq(n, d=1 / fs, device=sig.device)
    # mask for bandpass
    mask = torch.ones_like(freqs, dtype=sig.dtype)
    if effective_lowcut is not None:
        mask[freqs < effective_lowcut] = 0
    if effective_highcut is not None:
        mask[freqs > effective_highcut] = 0

    # perform FFT
    sig_fft = torch.fft.rfft(sig, dim=-1)
    # apply mask
    sig_fft = sig_fft * mask
    # perform inverse FFT
    sig_filtered = torch.fft.irfft(sig_fft, n=n, dim=-1)

    return sig_filtered


def baseline_removal(
    sig: torch.Tensor,
    fs: Union[int, float],
    window1: Optional[Union[int, float]] = 0.2,
    window2: Optional[Union[int, float]] = 0.6,
) -> torch.Tensor:
    """Remove baseline wander using sliding average (median filter alternative).

    This is an implementation of the baseline removal method using two
    sliding average windows, which is a fast alternative to median filtering.

    Parameters
    ----------
    sig : torch.Tensor
        Signal to be processed, assumed to have shape ``(..., n_leads, siglen)``.
    fs : int or float
        Sampling frequency of the signal.
    window1 : int or float, default 0.2
        The first window size in seconds.
    window2 : int or float, default 0.6
        The second window size in seconds.

    Returns
    -------
    torch.Tensor
        The signal with baseline wander removed.

    """
    if window1 is None and window2 is None:
        return sig

    ori_shape = sig.shape
    # Ensure 3D (batch, leads, siglen)
    sig = sig.reshape(-1, ori_shape[-2], ori_shape[-1])
    siglen = sig.shape[-1]

    baseline = sig
    for window in [window1, window2]:
        if window is None:
            continue
        kernel_size = int(round(window * fs))
        # Ensure kernel_size is within [1, siglen]
        if kernel_size < 1:
            kernel_size = 1
        if kernel_size > siglen:
            kernel_size = siglen
        # Make kernel_size odd when possible without going below 1
        if kernel_size % 2 == 0 and kernel_size > 1:
            kernel_size -= 1
        padding = kernel_size // 2
        # Use avg_pool1d for fast sliding average
        baseline = torch.nn.functional.avg_pool1d(
            torch.nn.functional.pad(baseline, (padding, padding), mode="reflect"),
            kernel_size=kernel_size,
            stride=1,
        )

    return (sig - baseline).reshape(ori_shape)
