""" """

import itertools
import re
import warnings
from copy import deepcopy
from typing import Tuple

import numpy as np
import pytest
import torch

from torch_ecg._preprocessors import (
    BandPass,
    BaselineRemove,
    MinMaxNormalize,
    NaiveNormalize,
    Normalize,
    PreProcessor,
    PreprocManager,
    Resample,
    ZScoreNormalize,
    preprocess_multi_lead_signal,
    preprocess_single_lead_signal,
)
from torch_ecg.cfg import CFG, DEFAULTS

test_sig = torch.randn(12, 80000).numpy()


class DummyPreProcessor(PreProcessor):
    def __init__(self) -> None:
        super().__init__()

    def apply(self, sig: np.ndarray, fs: int) -> Tuple[np.ndarray, int]:
        return sig, fs


def test_preproc_manager():
    sig = test_sig.copy()

    ppm = PreprocManager()
    assert ppm.empty
    sig, fs = ppm(sig, 200)
    ppm.add_(BandPass(0.5, 40))
    assert not ppm.empty
    ppm.add_(Resample(100), pos=0)
    ppm.add_(ZScoreNormalize())
    ppm.add_(BaselineRemove(), pos=1)
    assert len(ppm.preprocessors) == 4
    del ppm.preprocessors[-1]
    assert len(ppm.preprocessors) == 3
    ppm.add_(NaiveNormalize())
    ppm.add_(DummyPreProcessor(), pos=0)

    sig = test_sig.copy()
    sig, fs = ppm(sig, 200)

    config = CFG(
        random=True,
        resample={"fs": 500},
        bandpass={"filter_type": "fir"},
        normalize={"method": "min-max"},
        baseline_remove={"window1": 0.3, "window2": 0.7},
    )
    ppm = PreprocManager.from_config(config)
    assert ppm.random

    sig = test_sig.copy()
    sig, fs = ppm(sig, 200)

    ppm.random = False
    ppm.rearrange(
        new_ordering=[
            "baseline_remove",
            "resample",
            "bandpass",
            "normalize",
        ]
    )

    ppm.random = True
    with pytest.warns(RuntimeWarning, match="The preprocessors are applied in random order"):
        ppm.rearrange(
            new_ordering=[
                "bandpass",
                "baseline_remove",
                "resample",
                "normalize",
            ]
        )
    ppm.random = False

    with pytest.raises(AssertionError, match="Duplicate preprocessor names"):
        ppm.rearrange(
            new_ordering=[
                "bandpass",
                "baseline_remove",
                "resample",
                "normalize",
                "bandpass",
            ]
        )
    with pytest.raises(AssertionError, match="Number of preprocessors mismatch"):
        ppm.rearrange(
            new_ordering=[
                "bandpass",
                "baseline_remove",
                "resample",
            ]
        )

    with pytest.raises(ValueError, match="Invalid input ECG signal"):
        ppm(DEFAULTS.RNG.normal(size=(1, 1, 1, 5000)), 200)

    config = {}
    with pytest.warns(
        RuntimeWarning,
        match="No preprocessors added to the manager\\. You are using a dummy preprocessor",
    ):
        ppm = PreprocManager.from_config(config)
    assert ppm.empty
    sig = test_sig.copy()
    sig, fs = ppm(sig, 200)

    assert str(ppm) == repr(ppm)

    del ppm, sig, fs


def test_preproc_manager_warns_of_a_misspelt_name():
    """A key that is a misspelling of the name of a preprocessor names no preprocessor: the manager says so and names the preprocessor, where it used to leave the key out without a word."""
    with pytest.warns(
        RuntimeWarning,
        match="`band_pass` is no name of a preprocessor and is left out; did you mean `bandpass`",
    ):
        ppm = PreprocManager.from_config({"band_pass": {"lowcut": 0.5}})
    assert ppm.empty

    # the keys that are no names of preprocessors are passed over in silence
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".* is no name of a .*")
        ppm = PreprocManager.from_config({"bandpass": {"lowcut": 0.5}, "random_normalize": True})
    assert not ppm.empty


def test_preproc_manager_reads_a_bare_value_of_a_name():
    """The value of a key that names a preprocessor is a dict of its settings, True for its default settings, or False or None to leave it out; any other value raises TypeError, naming the key and its value. True used to be passed over in silence, and no preprocessor built, as a number was."""
    for value in [False, None]:
        with pytest.warns(RuntimeWarning, match="No preprocessors added"):
            assert PreprocManager.from_config({"fs": 500, "normalize": value}).empty

    default = PreprocManager.from_config({"fs": 500, "bandpass": True}).preprocessors[0]
    assert isinstance(default, BandPass)
    assert repr(default) == repr(PreprocManager.from_config({"fs": 500, "bandpass": {}}).preprocessors[0])

    for value in [0.5, 0, "z-score", [0.5]]:
        with pytest.raises(
            TypeError,
            match=re.escape(f"`normalize` is set to {value!r}, and the settings of a preprocessor are given in a dict"),
        ):
            PreprocManager.from_config({"fs": 500, "normalize": value})

    # the configuration of a dataset of the package leaves the bandpass filter out with None
    from torch_ecg.databases.datasets.cinc2021.cinc2021_cfg import CINC2021TrainCfg

    ppm = PreprocManager.from_config(deepcopy(CINC2021TrainCfg))
    assert [type(pp).__name__ for pp in ppm.preprocessors] == ["Normalize"]


def test_bandpass():
    sig = test_sig.copy()
    bp = BandPass(0, 40)
    sig, fs = bp(sig, 200)
    bp = BandPass(0.5, None)
    sig, fs = bp(sig, 200)

    assert str(bp) == repr(bp)


def test_baseline_remove():
    sig = test_sig.copy()
    br = BaselineRemove()
    sig, fs = br(sig, 200)
    br = BaselineRemove(0.3, 0.9)
    sig, fs = br(sig, 200)

    with pytest.warns(RuntimeWarning, match="values of `window1` and `window2` are switched"):
        br = BaselineRemove(0.9, 0.3)

    assert str(br) == repr(br)


def test_normalize():
    sig = test_sig.copy()
    std = 0.5 * np.ones(sig.shape[0])
    norm = Normalize(std=std, per_channel=True)
    sig, fs = norm(sig, 200)

    with pytest.raises(AssertionError, match="standard deviation should be positive"):
        norm = Normalize(std=0)
    with pytest.raises(AssertionError, match="standard deviations should all be positive"):
        norm = Normalize(std=np.zeros(sig.shape[0]))

    assert str(norm) == repr(norm)

    norm = MinMaxNormalize(per_channel=True)
    sig, fs = norm(sig, 200)

    assert str(norm) == repr(norm)

    norm = NaiveNormalize(per_channel=True)
    sig, fs = norm(sig, 200)

    assert str(norm) == repr(norm)

    norm = ZScoreNormalize(per_channel=True)
    sig, fs = norm(sig, 200)

    assert str(norm) == repr(norm)


def test_resample():
    sig = test_sig.copy()
    rsmp = Resample(fs=500)
    sig, fs = rsmp(sig, 200)
    rsmp = Resample(siglen=5000)
    sig, fs = rsmp(sig, 200)

    with pytest.raises(AssertionError, match="one and only one of `fs` and `siglen` should be set"):
        rsmp = Resample(fs=500, siglen=5000)
    with pytest.raises(AssertionError, match="one and only one of `fs` and `siglen` should be set"):
        rsmp = Resample()

    assert str(rsmp) == repr(rsmp)


def test_preprocess_multi_lead_signal():
    sig = torch.randn(12, 8000).numpy()
    fs = 200

    grid = itertools.product(
        ["lead_first", "channel_last"],  # sig_fmt
        [None, [0.2, 0.6]],  # bl_win
        [None, [0.5, 45], [-np.inf, 40], [1, fs]],  # band_fs
        ["butter", "fir"],  # filter_type
    )
    for sig_fmt, bl_win, band_fs, filter_type in grid:
        if sig_fmt == "channel_last":
            filt_sig = sig.transpose(1, 0)
        else:
            filt_sig = sig.copy()
        filt_sig = preprocess_multi_lead_signal(
            filt_sig,
            fs,
            sig_fmt=sig_fmt,
            bl_win=bl_win,
            band_fs=band_fs,
            filter_type=filter_type,
        )

    with pytest.raises(AssertionError, match="multi-lead signal should be 2d or 3d array"):
        preprocess_multi_lead_signal(sig[0], fs)
    with pytest.raises(AssertionError, match="multi-lead signal should be 2d or 3d array"):
        preprocess_multi_lead_signal(torch.randn(1, 1, 12, 8000).numpy(), fs)

    with pytest.raises(AssertionError, match="multi-lead signal format `xxx` not supported"):
        preprocess_multi_lead_signal(sig, fs, sig_fmt="xxx")

    with pytest.raises(AssertionError, match="Invalid frequency band"):
        preprocess_multi_lead_signal(sig, fs, band_fs=[1, 0.5])
    with pytest.raises(AssertionError, match="Invalid frequency band"):
        preprocess_multi_lead_signal(sig, fs, band_fs=[0, fs])

    with pytest.raises(ValueError, match="Unsupported filter type `xxx`"):
        preprocess_multi_lead_signal(sig, fs, band_fs=[0.5, 45], filter_type="xxx")

    # regression: 3-D (batch, samples, leads) channel_last input used to be
    # transposed back with `.T`, which reverses ALL axes and produces a
    # wrong shape; it must swap the last two axes only
    sig_3d = torch.randn(2, 12, 8000).numpy()
    out_lead_first = preprocess_multi_lead_signal(sig_3d, fs, sig_fmt="lead_first", band_fs=[0.5, 45])
    out_channel_last = preprocess_multi_lead_signal(np.swapaxes(sig_3d, -2, -1), fs, sig_fmt="channel_last", band_fs=[0.5, 45])
    assert out_channel_last.shape == (2, 8000, 12)
    assert np.allclose(out_channel_last, np.swapaxes(out_lead_first, -2, -1), atol=1e-6)


def test_preprocess_single_lead_signal():
    sig = torch.randn(8000).numpy()
    fs = 200

    grid = itertools.product(
        [None, [0.2, 0.6]],  # bl_win
        [None, [0.5, 45], [-np.inf, 40], [1, fs]],  # band_fs
        ["butter", "fir"],  # filter_type
    )
    for bl_win, band_fs, filter_type in grid:
        filt_sig = preprocess_single_lead_signal(
            sig,
            fs,
            bl_win=bl_win,
            band_fs=band_fs,
            filter_type=filter_type,
        )

    with pytest.raises(AssertionError, match="single-lead signal should be 1d array"):
        preprocess_single_lead_signal(sig[np.newaxis, ...], fs)

    with pytest.raises(AssertionError, match="Invalid frequency band"):
        preprocess_single_lead_signal(sig, fs, band_fs=[1, 0.5])
    with pytest.raises(AssertionError, match="Invalid frequency band"):
        preprocess_single_lead_signal(sig, fs, band_fs=[0, fs])

    with pytest.raises(ValueError, match="Unsupported filter type `xxx`"):
        preprocess_single_lead_signal(sig, fs, band_fs=[0.5, 45], filter_type="xxx")


def test_base_preprocessor():
    with pytest.raises(
        TypeError,
        match=f"Can't instantiate abstract class {PreProcessor.__name__}",
    ):
        PreProcessor()
