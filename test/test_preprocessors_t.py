""" """

import re
import warnings
from copy import deepcopy

import numpy as np
import pytest
import torch

from torch_ecg.cfg import CFG
from torch_ecg.preprocessors import (
    BandPass,
    BaselineRemove,
    MinMaxNormalize,
    NaiveNormalize,
    Normalize,
    PreprocManager,
    Resample,
    ZScoreNormalize,
)

test_sig = torch.randn(2, 12, 8000)
test_sig_np = test_sig.cpu().numpy()


class DummyPreProcessor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, sig: torch.Tensor) -> torch.Tensor:
        return sig


def test_preproc_manager() -> None:
    ppm = PreprocManager(random=True)
    assert ppm.random
    assert ppm.empty
    sig = test_sig.clone()
    sig = ppm(sig)

    ppm.add_(DummyPreProcessor())
    assert not ppm.empty
    ppm.add_(BandPass(fs=500))
    ppm.add_(BaselineRemove(fs=500))
    ppm.add_(Normalize(method="min-max"))
    ppm.add_(Resample(fs=300, dst_fs=500), pos=0)

    # Test with torch.Tensor
    sig = test_sig.clone()
    sig = ppm(sig)
    assert isinstance(sig, torch.Tensor)

    # Test with np.ndarray
    sig_np = test_sig_np.copy()
    sig_np = ppm(sig_np)
    assert isinstance(sig_np, np.ndarray)

    config = CFG(
        random=False,
        bandpass={"fs": 500},
        normalize={"method": "min-max"},
        resample={"fs": 500, "dst_fs": 300},
        baseline_remove={"fs": 500},
        xxx={"fs": 500},  # ignored by `from_config`
    )
    ppm = PreprocManager.from_config(config)
    assert not ppm.random

    sig = test_sig.clone()
    sig = ppm(sig)

    ppm.rearrange(
        new_ordering=[
            "resample",
            "bandpass",
            "baseline_remove",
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

    with pytest.warns(RuntimeWarning, match="No preprocessors added to the manager"):
        ppm = PreprocManager.from_config({"random": True})

    with pytest.warns(RuntimeWarning, match="No preprocessors added to the manager"):
        ppm = PreprocManager.from_config({"bandpass": False})

    del ppm, sig


def test_preproc_manager_warns_of_a_misspelt_name() -> None:
    """A key that is a misspelling of the name of a preprocessor names no preprocessor: the manager says so and names the preprocessor, where it used to leave the key out without a word."""
    with pytest.warns(
        RuntimeWarning,
        match="`band_pass` is no name of a registered preprocessor and is left out; did you mean `bandpass`",
    ):
        ppm = PreprocManager.from_config(CFG(random=False, fs=500, band_pass={"lowcut": 0.5}))
    assert len(ppm.preprocessors) == 0

    # the keys that are no names of preprocessors, among them the names of the augmenters,
    # are passed over in silence, for `config` can be the whole training configuration
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r".* is no name of a .*")
        ppm = PreprocManager.from_config(
            CFG(random=False, fs=500, bandpass={"lowcut": 0.5}, baseline_wander={}, random_renormalize={}, db_dir="nowhere")
        )
    assert len(ppm.preprocessors) == 1


def test_preproc_manager_reads_a_bare_value_of_a_name() -> None:
    """The value of a key that names a preprocessor is a dict of its settings, True for its default settings, or False or None to leave it out; any other value raises TypeError, naming the key and its value. None used to be taken for True, which raised on a preprocessor that needs `fs` when the configuration has none, and a number gave the default settings without a word."""
    for value in [False, None]:
        with pytest.warns(RuntimeWarning, match="No preprocessors added"):
            assert PreprocManager.from_config(CFG(fs=500, normalize=value)).empty

    default = PreprocManager.from_config(CFG(fs=500, bandpass=True)).preprocessors[0]
    assert isinstance(default, BandPass) and default.fs == 500
    assert repr(default) == repr(PreprocManager.from_config(CFG(fs=500, bandpass={})).preprocessors[0])
    # the default settings do not do when the configuration gives no `fs`
    with pytest.raises(TypeError, match=re.escape("`bandpass` is set to `True`, and its default settings do not do")):
        PreprocManager.from_config(CFG(bandpass=True))

    for value in [0.5, 0, "z-score", [0.5]]:
        with pytest.raises(
            TypeError,
            match=re.escape(f"`normalize` is set to {value!r}, and the settings of a preprocessor are given in a dict"),
        ):
            PreprocManager.from_config(CFG(fs=500, normalize=value))

    # a setting of the wrong type in a dict is reported as the preprocessor reports it
    with pytest.raises(TypeError, match="^unsupported operand type"):
        PreprocManager.from_config(CFG(resample={"fs": 500, "dst_fs": "x"}))

    # the configuration of a dataset of the package leaves the bandpass filter out with None
    from torch_ecg.databases.datasets.cinc2020.cinc2020_cfg import CINC2020TrainCfg

    ppm = PreprocManager.from_config(deepcopy(CINC2020TrainCfg))
    assert [type(pp).__name__ for pp in ppm.preprocessors] == ["Normalize"]


def test_bandpass() -> None:
    from torch_ecg.utils.utils_signal_t import bandpass_filter

    bp = BandPass(fs=500)
    # Tensor
    sig = test_sig.clone()
    sig = bp(sig)
    assert isinstance(sig, torch.Tensor)
    # ndarray
    sig_np = test_sig_np.copy()
    sig_np = bp(sig_np)
    assert isinstance(sig_np, np.ndarray)

    # lowcut=0 now warns and disables the high-pass side (treated as lowpass)
    bp = BandPass(fs=500, lowcut=0, highcut=40)
    sig = test_sig.clone()
    with pytest.warns(RuntimeWarning, match="lowcut <= 0"):
        sig = bp(sig)

    bp = BandPass(fs=500, lowcut=1.5, highcut=None, inplace=False)
    sig = test_sig.clone()
    sig = bp(sig)

    # highcut >= nyquist warns and disables the low-pass side (treated as highpass)
    with pytest.warns(RuntimeWarning, match="highcut >= Nyquist"):
        bandpass_filter(test_sig.clone(), fs=500, lowcut=1.0, highcut=250.0)

    # invalid fs
    with pytest.raises(ValueError, match="fs must be a positive real number"):
        bandpass_filter(test_sig.clone(), fs=-1)

    # lowcut >= nyquist raises
    with pytest.raises(ValueError, match="lowcut must be less than Nyquist"):
        bandpass_filter(test_sig.clone(), fs=500, lowcut=300.0)

    # highcut <= 0 raises
    with pytest.raises(ValueError, match="highcut must be positive"):
        bandpass_filter(test_sig.clone(), fs=500, highcut=-5.0)

    # lowcut >= highcut raises
    with pytest.raises(ValueError, match="lowcut must be less than highcut"):
        bandpass_filter(test_sig.clone(), fs=500, lowcut=80.0, highcut=40.0)

    del bp, sig


def test_baseline_remove() -> None:
    br = BaselineRemove(fs=500, inplace=False)
    # Tensor
    sig = test_sig.clone()
    sig = br(sig)
    assert isinstance(sig, torch.Tensor)
    # ndarray
    sig_np = test_sig_np.copy()
    sig_np = br(sig_np)
    assert isinstance(sig_np, np.ndarray)

    br = BaselineRemove(fs=500, window1=0.3, window2=0.7)
    sig = test_sig.clone()
    sig = br(sig)

    with pytest.warns(RuntimeWarning, match="values of `window1` and `window2` are switched"):
        br = BaselineRemove(fs=500, window1=0.7, window2=0.3)

    del br, sig


def test_normalize() -> None:
    norm = Normalize(method="min-max", inplace=False)
    # Tensor
    sig = test_sig.clone()
    sig = norm(sig)
    assert isinstance(sig, torch.Tensor)
    # ndarray
    sig_np = test_sig_np.copy()
    sig_np = norm(sig_np)
    assert isinstance(sig_np, np.ndarray)

    norm = Normalize(method="z-score")
    sig = test_sig.clone()
    sig = norm(sig)

    norm = MinMaxNormalize()
    sig = test_sig.clone()
    sig = norm(sig)

    norm = ZScoreNormalize()
    sig = test_sig.clone()
    sig = norm(sig)

    norm = NaiveNormalize()
    sig = test_sig.clone()
    sig = norm(sig)

    del norm, sig


def test_resample() -> None:
    rsmp = Resample(fs=500, dst_fs=300)
    # Tensor
    sig = test_sig.clone()
    sig = rsmp(sig)
    assert isinstance(sig, torch.Tensor)
    # ndarray
    sig_np = test_sig_np.copy()
    sig_np = rsmp(sig_np)
    assert isinstance(sig_np, np.ndarray)

    del rsmp, sig


def test_resample_missing_dst() -> None:
    # `fs` alone specifies the source sampling frequency only; without
    # `dst_fs` or `siglen` the resampling target is undefined, which used
    # to crash only at `forward` time with an obscure message
    with pytest.raises(AssertionError, match="either `dst_fs` or `siglen` should be set"):
        Resample(fs=500)
