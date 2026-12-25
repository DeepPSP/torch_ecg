""" """

import importlib
import pkgutil
import re
import warnings

import numpy as np
import pytest
import torch

import torch_ecg.databases.datasets as datasets
from torch_ecg.augmenters import (
    Augmenter,
    AugmenterManager,
    BaselineWanderAugmenter,
    CutMix,
    LabelSmooth,
    Mixup,
    RandomFlip,
    RandomMasking,
    RandomRenormalize,
    StretchCompress,
    StretchCompressOffline,
)
from torch_ecg.augmenters.baseline_wander import _gen_baseline_wander
from torch_ecg.cfg import CFG
from torch_ecg.preprocessors import PreprocManager

SIG_LEN = 2000
BATCH_SIZE = 2
N_LEADS = 12
_NO_NAME_OF = r".* is no name of a .*"  # the warning of a misspelt name, in what the managers raise


def test_base_augmenter():
    with pytest.raises(
        TypeError,
        match=f"Can't instantiate abstract class {Augmenter.__name__}",
    ):
        aug = Augmenter()


def test_augmenter_manager():
    # all use default config
    config = CFG(
        random=False,
        fs=500,
        baseline_wander={},
        label_smooth={},
        mixup={},
        random_flip={},
        random_masking={},
        random_renormalize={},
        stretch_compress={},
    )
    am = AugmenterManager.from_config(config)

    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask1 = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 3), dtype=torch.float32)
    mask2 = torch.randint(0, 3, (BATCH_SIZE, SIG_LEN), dtype=torch.long)
    sig, label, mask1, mask2 = am(sig, label, mask1, mask2)

    am.rearrange(
        new_ordering=[
            "stretch_compress",
            "random_masking",
            "baseline_wander",
            "random_renormalize",
            "random_flip",
            "label_smooth",
            "mixup",
        ]
    )

    am.random = True
    sig, label, mask1, mask2 = am(sig, label, mask1, mask2)

    with pytest.warns(RuntimeWarning, match="The augmenters are applied in random order"):
        am.random = True
        am.rearrange(
            new_ordering=[
                "mixup",
                "random_masking",
                "random_flip",
                "baseline_wander",
                "random_renormalize",
                "label_smooth",
                "stretch_compress",
            ]
        )
    am.random = False

    with pytest.raises(AssertionError, match="Duplicate augmenter names"):
        am.rearrange(
            new_ordering=[
                "stretch_compress",
                "random_masking",
                "baseline_wander",
                "random_renormalize",
                "random_flip",
                "label_smooth",
                "mixup",
                "random_masking",
            ]
        )

    with pytest.raises(AssertionError, match="Number of augmenters mismatch"):
        am.rearrange(
            new_ordering=[
                "stretch_compress",
                "random_masking",
                "baseline_wander",
                "random_renormalize",
                "random_flip",
                "label_smooth",
            ]
        )

    with pytest.raises(AssertionError, match="Unknown augmenter name: `.+`"):
        am.rearrange(
            new_ordering=[
                "stretch_compress",
                "random_masking",
                "baseline_wander",
                "random_normalize",  # typo
                "random_flip",
                "label_smooth",
                "mixup",
            ]
        )

    assert re.search("augmenters = \\[", repr(am))


def test_augmenter_manager_warns_of_a_misspelt_name():
    """A key that is a misspelling of the name of an augmenter names no augmenter: the manager says so and names the augmenter, where it used to leave the key out without a word."""
    config = CFG(
        random=False,
        fs=500,
        strecth_compress={},
        batch_size=32,
        normalize={"method": "min-max"},  # a preprocessor, which is no augmenter
    )
    with pytest.warns(
        RuntimeWarning,
        match="`strecth_compress` is no name of a registered augmenter and is left out; did you mean `stretch_compress`",
    ):
        am = AugmenterManager.from_config(config)
    assert len(am.augmenters) == 0

    # another case, or other separators, make no other name to the eye, but to the registry
    with pytest.warns(RuntimeWarning, match="did you mean `random_flip`"):
        am = AugmenterManager.from_config(CFG(random=False, fs=500, Random_Flip={}))
    assert len(am.augmenters) == 0

    # the keys that are no names of augmenters are passed over in silence, for `config` can be the whole training configuration
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=_NO_NAME_OF)
        am = AugmenterManager.from_config(
            CFG(random=False, fs=500, stretch_compress={}, batch_size=32, monitor="loss", random_mask=0, label_smoothing=0.1)
        )
    assert len(am.augmenters) == 1


def test_augmenter_manager_reads_a_bare_value_of_a_name():
    """The value of a key that names an augmenter is a dict of its settings, True for its default settings, or False or None to leave it out; any other value raises TypeError, naming the key and its value, since it can only be a setting written the wrong way, as 0.8 for {"prob": 0.8}. None used to give the augmenter its default settings, and so did a number, without a word."""
    for value in [False, None]:
        assert len(AugmenterManager.from_config(CFG(fs=500, random_flip=value)).augmenters) == 0

    default = AugmenterManager.from_config(CFG(fs=500, random_flip=True)).augmenters[0]
    assert isinstance(default, RandomFlip) and default.fs == 500
    # the augmenter that an empty dict gives, with the `fs` of the configuration
    assert repr(default) == repr(AugmenterManager.from_config(CFG(fs=500, random_flip={})).augmenters[0])
    set_ = AugmenterManager.from_config(CFG(fs=500, random_flip={"prob": 0.8})).augmenters[0]
    assert np.allclose(set_.prob, 0.8)

    for value in [0.8, 0, "on", [0.8]]:
        with pytest.raises(
            TypeError,
            match=re.escape(f"`random_flip` is set to {value!r}, and the settings of an augmenter are given in a dict"),
        ):
            AugmenterManager.from_config(CFG(fs=500, random_flip=value))


def test_the_training_configurations_of_the_package_are_passed_over_in_silence():
    """The trainer and the datasets hand their whole training configuration to the two managers: no key of the configurations of the package is taken for a misspelling."""
    configurations = []
    for module_info in pkgutil.walk_packages(datasets.__path__, prefix=datasets.__name__ + "."):
        module = importlib.import_module(module_info.name)
        configurations += [
            config for name, config in vars(module).items() if name.endswith("TrainCfg") and isinstance(config, CFG)
        ]
    assert len(configurations) >= 6
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=_NO_NAME_OF)
        for config in configurations:
            # the keys as they are, each with False for its value: the managers then look at the names alone
            names = {key: False for key in config if not key.startswith("_")}
            AugmenterManager.from_config(names)
            PreprocManager.from_config(names)


def test_baseline_wander_augmenter():
    blw = BaselineWanderAugmenter(300, prob=0.7, inplace=False)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    sig, _ = blw(sig, label)

    assert str(blw) == repr(blw)

    noise = _gen_baseline_wander(
        siglen=sig.shape[-1],
        fs=blw.fs,
        bw_fs=blw.bw_fs,
        amplitude=blw.ampl_ratio[1],
        amplitude_gaussian=blw.gaussian[1],
    )
    noise = _gen_baseline_wander(
        siglen=sig.shape[-1],
        fs=blw.fs,
        bw_fs=1.5,
        amplitude=0.05,
        amplitude_gaussian=blw.gaussian[1],
    )


def test_cutmix_augmenter():
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 3), dtype=torch.float32)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)

    cm = CutMix(fs=500, prob=0.7, beta=0.6)
    sig, label, mask = cm(sig, label, mask)
    assert sig.shape == (BATCH_SIZE, N_LEADS, SIG_LEN)
    assert label.shape == (BATCH_SIZE, 26)
    assert mask.shape == (BATCH_SIZE, SIG_LEN, 3)

    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 3), dtype=torch.float32)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)

    cm = CutMix(fs=500, prob=0.4, inplace=False, num_mix=2)
    new_sig, new_label, new_mask = cm(sig, label, mask)
    assert new_sig.shape == (BATCH_SIZE, N_LEADS, SIG_LEN)
    assert new_label.shape == (BATCH_SIZE, 26)
    assert new_mask.shape == (BATCH_SIZE, SIG_LEN, 3)
    new_sig, new_mask = cm(sig, mask)
    assert new_sig.shape == (BATCH_SIZE, N_LEADS, SIG_LEN)
    assert new_mask.shape == (BATCH_SIZE, SIG_LEN, 3)

    assert str(cm) == repr(cm)

    with pytest.raises(AssertionError, match="`label` should NOT be categorical labels"):
        label = torch.randint(0, 26, (BATCH_SIZE,), dtype=torch.long)
        cm(sig, label)

    with pytest.raises(AssertionError, match="`num_mix` must be a positive integer, but got `.+`"):
        cm = CutMix(fs=500, num_mix=0)
    with pytest.raises(AssertionError, match="Probability must be between 0 and 1"):
        cm = CutMix(fs=500, prob=1.1)
    with pytest.raises(
        AssertionError,
        match="`alpha` and `beta` must be positive, but got `.+` and `.+`",
    ):
        cm = CutMix(fs=500, alpha=0, beta=0)


def test_label_smooth():
    ls = LabelSmooth(inplace=False)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    _, label = ls(None, label)
    ls = LabelSmooth(smoothing=0.0)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    _, label = ls(None, label)

    assert str(ls) == repr(ls)


def test_mixup():
    mixup = Mixup()
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    sig, label = mixup(sig, label)
    mixup = Mixup(inplace=False)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    sig, label = mixup(sig, label)

    assert str(mixup) == repr(mixup)


def test_random_flip():
    rf = RandomFlip()
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rf(sig, None)
    rf = RandomFlip(inplace=False, per_channel=False)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rf(sig, None)
    rf = RandomFlip(prob=0.0, per_channel=False)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rf(sig, None)

    assert str(rf) == repr(rf)


def test_random_masking():
    rm = RandomMasking(fs=500, prob=0.7)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    critical_points = [np.arange(250, SIG_LEN - 250, step=400) for _ in range(BATCH_SIZE)]
    sig, _ = rm(sig, None, critical_points=critical_points)
    rm = RandomMasking(fs=500, prob=0.3, inplace=False)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rm(sig, None, critical_points=critical_points)
    rm = RandomMasking(fs=500, prob=0.0)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rm(sig, None, critical_points=critical_points)

    assert str(rm) == repr(rm)


def test_random_renormalize():
    rrn = RandomRenormalize(per_channel=True, prob=0.7)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rrn(sig, None)

    # TODO: fix errors in the following tests
    # rrn = RandomRenormalize(mean=np.zeros((N_LEADS, 1)), std=np.ones((N_LEADS, 1)), per_channel=True)
    # sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    # sig, _ = rrn(sig, None)

    rrn = RandomRenormalize(mean=np.zeros((N_LEADS,)), std=np.ones((N_LEADS,)), inplace=False)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rrn(sig, None)

    rrn = RandomRenormalize(prob=0.0)
    sig = torch.randn(BATCH_SIZE, N_LEADS, SIG_LEN)
    sig, _ = rrn(sig, None)

    assert str(rrn) == repr(rrn)


def test_stretch_compress():
    sc = StretchCompress(inplace=False)
    sig = torch.randn((BATCH_SIZE, N_LEADS, SIG_LEN))
    # labels = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 26))
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 3), dtype=torch.float32)
    sig, label, mask = sc(sig, label, mask)
    assert sig.shape == (BATCH_SIZE, N_LEADS, SIG_LEN)
    assert label.shape == (BATCH_SIZE, 26)
    assert mask.shape == (BATCH_SIZE, SIG_LEN, 3)
    label = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN // 2, 26), dtype=torch.float32)
    assert label.shape == (BATCH_SIZE, SIG_LEN // 2, 26)

    sig = torch.randn((BATCH_SIZE, N_LEADS, SIG_LEN))
    # labels = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 26))
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN // 8, 3), dtype=torch.float32)
    for _ in range(5):
        # generate 5 times
        sig, label, mask = sc._generate(sig, label, mask)
    # generate with only sig
    sig = sc._generate(sig)

    sc = StretchCompress(prob=0.0)
    sig = torch.randn((BATCH_SIZE, N_LEADS, SIG_LEN))
    # labels = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 26))
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN // 8, 3), dtype=torch.float32)
    sig, label, mask = sc(sig, label, mask)
    assert sig.shape == (BATCH_SIZE, N_LEADS, SIG_LEN)
    assert label.shape == (BATCH_SIZE, 26)
    assert mask.shape == (BATCH_SIZE, SIG_LEN // 8, 3)

    sig = torch.randn((BATCH_SIZE, N_LEADS, SIG_LEN))
    # labels = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN, 26))
    label = torch.randint(0, 2, (BATCH_SIZE, 26), dtype=torch.float32)
    mask = torch.randint(0, 2, (BATCH_SIZE, SIG_LEN // 8, 3), dtype=torch.float32)
    for _ in range(5):
        # generate 5 times
        sig, label, mask = sc._generate(sig, label, mask)
    # generate with only sig
    sig = sc._generate(sig)

    assert str(sc) == repr(sc)


def test_stretch_compress_offline():
    sco = StretchCompressOffline()
    seglen = 600
    sig = torch.randn((N_LEADS, 60000)).numpy()
    labels = torch.ones((60000, 3)).numpy().astype(int)
    masks = torch.ones((60000, 1)).numpy().astype(int)
    segments = sco(seglen, sig, labels, masks, critical_points=[10000, 30000])

    sig = torch.randn((N_LEADS, 60)).numpy()
    labels = torch.ones((60, 3)).numpy().astype(int)
    masks = torch.ones((60, 1)).numpy().astype(int)
    segments = sco(seglen, sig, labels, masks)

    sig = torch.randn((N_LEADS, 800)).numpy()
    labels = torch.ones((800, 3)).numpy().astype(int)
    masks = torch.ones((800, 1)).numpy().astype(int)
    segments = sco(seglen, sig, labels, masks)

    assert str(sco) == repr(sco)

    for _ in range(5):
        # generate 5 times
        aug_seg, aug_labels, aug_masks, start_idx, end_idx = sco._StretchCompressOffline__generate_segment(
            seglen, sig, labels, masks, end_idx=sig.shape[-1] + 200
        )
        assert end_idx == sig.shape[-1]
        aug_seg, aug_labels, aug_masks, start_idx, end_idx = sco._StretchCompressOffline__generate_segment(
            seglen, sig, labels, masks, end_idx=seglen - 200
        )
        assert start_idx == 0
