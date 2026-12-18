""" """

import numpy as np
import pytest
import torch

from torch_ecg.cfg import CFG, DEFAULTS, DTYPE


def test_cfg():
    c = CFG(hehe={"a": 1, "b": 2})
    c.update(hehe={"a": [-1]})
    assert str(c) == repr(c) == r"{'hehe': {'a': [-1], 'b': 2}}"
    c.update(hehe={"c": -10})
    assert str(c) == repr(c) == r"{'hehe': {'a': [-1], 'b': 2, 'c': -10}}"
    assert c.hehe.pop("a") == [-1]
    assert str(c) == repr(c) == r"{'hehe': {'b': 2, 'c': -10}}"

    c = CFG({1: 2, 3: 4})
    assert str(c) == repr(c) == r"{1: 2, 3: 4}"

    with pytest.raises(TypeError, match="expected at most 1 arguments, got 2"):
        CFG(1, 2)


def test_dtype():
    dtp = DTYPE("float32")
    assert str(dtp) == repr(dtp) == "DTYPE(STR='float32', NP=dtype('float32'), TORCH=torch.float32, INT=32)"

    with pytest.raises(TypeError, match="data type 'hehe' not understood"):
        DTYPE("hehe")

    with pytest.raises(AssertionError, match="inconsistent dtype"):
        DTYPE("float32", INT=64)


def test_defaults():
    assert DEFAULTS.DTYPE == DTYPE("float32")
    assert DEFAULTS.dtype == torch.float32
    DEFAULTS.change_dtype(torch.float16)
    assert DEFAULTS.dtype == torch.float16
    DEFAULTS.change_dtype(np.float32)
    assert DEFAULTS.dtype == torch.float32

    with pytest.raises(TypeError, match="`dtype` must be a str or np.dtype or torch.dtype"):
        DEFAULTS.change_dtype(32)
    with pytest.raises(AssertionError, match="`dtype` must be one of "):
        DEFAULTS.change_dtype("float128")

    assert DEFAULTS.SEED == 42
    DEFAULTS.set_seed(100)
    assert DEFAULTS.SEED == 100


def test_cfg_reserved_keys():
    """Keys that would shadow the dict API must be rejected loudly."""
    for key in ["keys", "values", "items", "get", "pop", "update", "clear", "copy", "setdefault", "todict"]:
        with pytest.raises(ValueError, match="reserved"):
            CFG({key: 1})
        c = CFG()
        with pytest.raises(ValueError, match="reserved"):
            setattr(c, key, 1)
        with pytest.raises(ValueError, match="reserved"):
            c[key] = 1
        with pytest.raises(ValueError, match="reserved"):
            c.update({key: 1})


def test_cfg_dict_typed_field():
    """Regression: a dict-typed field used to be converted with
    `self.__class__`, routing it through the subclass constructor and
    crashing CFG subclasses with stricter `__init__` (e.g. the Output
    family documented this in its `_KNOWN_ISSUES`)."""
    from torch_ecg.components.outputs import ClassificationOutput

    output = ClassificationOutput(classes=["AF", "N", "SPB"], pred=np.ones((1, 3)), prob=np.ones((1, 3)), d={"d": 1})
    # both interfaces must work for the dict-typed field
    assert output.d == {"d": 1}
    assert output["d"] == {"d": 1}


def test_cfg_update_deepcopies_replacement():
    """Regression: when `update` replaces a non-mapping value (e.g. None)
    with a mapping, the source must not be shared with the target."""
    source = {"monitor": {"val": [1, 2]}}
    c = CFG(monitor=None)
    c.update(source)
    source["monitor"]["val"].append(3)
    assert c.monitor.val == [1, 2]

    source = {"monitor": {"val": [1, 2]}}
    c2 = CFG(monitor=None)
    c2.update(**source)
    source["monitor"]["val"].append(4)
    assert c2.monitor.val == [1, 2]


def test_cfg_repr_keeps_callable_placeholder():
    def foo():
        pass

    c = CFG(fn=foo, n=1)
    assert "<callable: foo>" in repr(c)
    assert "<callable: foo>" in str(c)
    assert "'n': 1" in repr(c)


def test_cfg_deepcopy():
    import pickle
    from copy import deepcopy

    c = CFG(a=CFG(b=[1, {"c": 2}]), n=None)
    # update REPLACES list values (no merging for sequences)
    c.update(a=CFG(b=[1, {"d": 3}]))
    assert c.a.b == [1, {"d": 3}]
    c2 = deepcopy(c)
    assert c2 == c
    assert c2.a.b[1].d == 3
    c2.a.b.append(4)
    assert c.a.b == [1, {"d": 3}]
    # attribute view preserved on the copy
    assert c2.a.b[1].d == 3

    # deepcopy of a subclass with a strict __init__ must not crash
    from torch_ecg.components.outputs import ClassificationOutput

    output = ClassificationOutput(classes=["AF"], pred=np.ones((1, 1)), prob=np.ones((1, 1)))
    output2 = deepcopy(output)
    assert output2.classes == ["AF"]

    # pickle round-trip (configs are pickled inside saved checkpoints)
    blob = pickle.dumps(c)
    c3 = pickle.loads(blob)
    assert c3 == c
    assert c3.a.b[1].d == 3


def test_cfg_del_removes_both_views():
    """Deleting a key deletes its attribute with it, and the other way round."""
    config = CFG()
    config.a = 1
    del config.a
    assert "a" not in config and not hasattr(config, "a")
    config.b = 2
    del config["b"]
    assert "b" not in config and not hasattr(config, "b")
    # a key without an attribute, set through the dict API alone, goes both ways
    dict.__setitem__(config, "c", 3)
    del config.c
    assert "c" not in config
    dict.__setitem__(config, "c", 3)
    del config["c"]
    assert "c" not in config
    with pytest.raises(AttributeError):
        del config.d
    with pytest.raises(KeyError):
        del config["d"]
    # `pop` still returns the value, and removes both views
    config.e = 5
    popped = config.pop("e")
    assert popped == 5
    assert "e" not in config and not hasattr(config, "e")
    popped = config.pop("e", 0)
    assert popped == 0


def test_block_configs_without_activation_keywords():
    """The `del` statements of the block configs take effect."""
    from torch_ecg.model_configs.cnn.cpsc import cpsc_block_mish, cpsc_block_swish
    from torch_ecg.model_configs.cnn.vgg import vgg_block_mish, vgg_block_swish

    for block in [cpsc_block_mish, cpsc_block_swish, vgg_block_mish, vgg_block_swish]:
        assert "kw_activation" not in block


def test_cfg_dict_methods_keep_both_views_together():
    """`clear`, `popitem`, `setdefault` and `|=` treat a key and its attribute as one."""
    config = CFG()
    config.a, config.b = 1, 2
    config.setdefault("c", 3)
    assert config.c == 3 and config["c"] == 3
    kept = config.setdefault("c", 4)
    assert kept == 3
    config |= {"d": 4}
    assert config.d == 4 and config["d"] == 4
    assert config.popitem() == ("d", 4)
    assert "d" not in config and not hasattr(config, "d")
    config.clear()
    assert len(config) == 0 and not hasattr(config, "a") and not hasattr(config, "c")
    with pytest.raises(KeyError):
        config.popitem()


def test_cfg_copy_keeps_both_views():
    """`copy()` returns a `CFG`, with the keys and the attributes of the original."""
    from torch_ecg.components.inputs import InputConfig
    from torch_ecg.components.outputs import ClassificationOutput

    config = CFG(a=CFG(b=[1, 2]), n=1)
    dict.__setitem__(config, "not an identifier", 2)
    copied = config.copy()
    assert type(copied) is CFG
    assert copied == config
    assert copied.a.b == [1, 2]
    # shallow, like `dict.copy`: the values are shared
    assert copied.a is config.a
    # a key that has no attribute keeps having none
    assert "not an identifier" not in vars(copied)
    copied.c = 3
    assert "c" not in config

    # subclasses keep their class, also when their `__init__` demands arguments
    for config in [
        InputConfig(input_type="waveform", n_channels=12, n_samples=5000),
        ClassificationOutput(classes=["AF"], pred=np.ones((1, 1)), prob=np.ones((1, 1))),
    ]:
        copied = config.copy()
        assert type(copied) is type(config)
        assert copied.keys() == config.keys()
        assert vars(copied).keys() == vars(config).keys()


def test_cfg_or_keeps_both_views():
    """`config | other` and `other | config` return a `CFG`, with the nested configs as copies."""
    from collections import OrderedDict, UserDict
    from copy import deepcopy
    from operator import or_

    from torch_ecg.components.inputs import InputConfig

    config = CFG(a=CFG(x=1, y=1), n=1)
    other = CFG(a=CFG(y=2), b=CFG(z=[3]))
    merged = config | other
    assert type(merged) is CFG
    assert merged.a.y == 2 and merged.b.z == [3]
    assert merged == CFG(a=CFG(x=1, y=2), n=1, b=CFG(z=[3]))
    # the same as `|=`, done on a copy
    updated = deepcopy(config)
    updated |= other
    assert updated == merged
    # the operands are as they were, and keep being so when the result is changed
    merged.a.w = 9
    merged.c = 0
    assert config == CFG(a=CFG(x=1, y=1), n=1)
    assert other == CFG(a=CFG(y=2), b=CFG(z=[3]))

    # the other way round, the config wins where both have a key
    plain = {"a": {"y": 2}, "b": {"z": [3]}}
    merged = plain | config
    assert type(merged) is CFG
    assert merged == CFG(a=CFG(x=1, y=1), n=1, b=CFG(z=[3]))
    assert plain == {"a": {"y": 2}, "b": {"z": [3]}}
    merged = CFG(a=CFG(y=2)) | config
    assert merged.a == {"x": 1, "y": 1}

    with pytest.raises(TypeError):
        or_(config, 5)
    with pytest.raises(TypeError):
        or_(5, config)
    # another subclass of `dict` on the left, or a mapping that is not a `dict`, handles `|` itself
    assert not isinstance(OrderedDict(a=2) | config, CFG)
    assert not isinstance(config | UserDict(a=2), CFG)

    # subclasses keep their class
    input_config = InputConfig(input_type="waveform", n_channels=12, n_samples=5000)
    merged = input_config | {"n_samples": 10}
    assert type(merged) is InputConfig and merged.n_samples == 10
    assert type({"n_channels": 1} | input_config) is InputConfig


def test_cfg_todict():
    """`todict()` gives plain data, for the libraries that refuse a `CFG`."""
    array = np.ones((2, 2))
    config = CFG(a=CFG(b=[1, CFG(c=2)]), n=array, name="x")
    dict.__setitem__(config, "t", (3, CFG(c=4)))
    plain = config.todict()
    assert plain == {"a": {"b": [1, {"c": 2}]}, "n": array, "name": "x", "t": (3, {"c": 4})}
    assert type(plain) is dict and type(plain["a"]) is dict and type(plain["a"]["b"][1]) is dict
    assert type(plain["t"]) is tuple
    # the other values are passed on as they are, and the config is as it was
    assert plain["n"] is array
    assert isinstance(config.a.b[1], CFG) and isinstance(config["t"][1], CFG)

    yaml = pytest.importorskip("yaml")
    config = CFG(a=CFG(b=[1, 2]), name="x")
    with pytest.raises(yaml.representer.RepresenterError):
        yaml.safe_dump(config)
    assert yaml.safe_load(yaml.safe_dump(config.todict())) == config.todict()
