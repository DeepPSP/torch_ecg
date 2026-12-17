"""The keys of the shipped model configs are all read by their models.

A config key that nothing reads is a key misspelt somewhere: the model
silently falls back to its default.  ``ATI_CNN_CONFIG`` used to set the
dropout between its LSTM layers under ``rnn.lstm.dropout``, while the model
reads ``rnn.lstm.dropouts``, so the value was never used.

The check here has two stages.

First, each model is built from its shipped config, once as shipped and once
with each of its alternatives selected, and every key that is read from the
config on the way is recorded.  A key that was read is read.  A key that was
not read is a suspect: it may be read in a way the recorder can not see.

Second, every suspect has its value changed and its model built again, with
the same seed.  A model that comes out the same was not told about the key:
the key is read by nothing.  Such keys are listed in :data:`UNREAD_KEYS` with
the reason, or the test fails.

What the recorder sees
----------------------
A key read through a :class:`~torch_ecg.cfg.CFG` node: by attribute
(``config.rnn.lstm.dropouts``), by item (``config["rnn"]``), by ``get`` or by
``pop``.  Reads made by ``CFG`` itself when it merges, copies or prints a
config do not count.  A key a module takes as a parameter of its constructor
counts as read.

A config subtree that a model hands to a module by unpacking
(``BACKBONES.build(name, **cnn_config)``) is followed into the module when
the module keeps a config: a nested config the two still share tells where
the subtree sat.  A subtree handed to a module which keeps no config, a node
that was iterated, and a node that was unpacked into a function reading
``**kwargs`` directly are suspects that only the second stage can clear.

"""

import fnmatch
import hashlib
import inspect
import sys
from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

import torch_ecg.model_configs as model_configs
from torch_ecg.cfg import CFG
from torch_ecg.models import ECG_CRNN, ECG_SEQ_LAB_NET, ECG_SUBTRACT_UNET, ECG_UNET, RR_LSTM
from torch_ecg.utils.registry import Registry

_CFG_FILE = sys.modules[CFG.__module__].__file__
# reading these attributes of a config node takes all of it, not one key
_WHOLE_NODE = frozenset(["items", "keys", "values", "popitem"])
# these say nothing about the keys of a config node
_NOT_A_READ = frozenset(["update", "setdefault", "copy", "clear"])

N_LEADS, SEQ_LEN, BATCH_SIZE = 12, 2000, 2
CLASSES = [f"class_{idx}" for idx in range(5)]
SIGNAL = torch.randn(BATCH_SIZE, N_LEADS, SEQ_LEN)
RR_INTERVALS = torch.randn(100, BATCH_SIZE, 1)


def _run_signal(model: torch.nn.Module) -> torch.Tensor:
    out = model(SIGNAL)
    model.compute_output_shape(seq_len=SEQ_LEN, batch_size=BATCH_SIZE)
    return out


def _run_rr(model: torch.nn.Module) -> torch.Tensor:
    out = model(RR_INTERVALS)
    model.compute_output_shape(seq_len=RR_INTERVALS.shape[0], batch_size=BATCH_SIZE)
    return out


def _crnn(config: CFG) -> torch.nn.Module:
    return ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config)


def _rr_lstm(config: CFG) -> torch.nn.Module:
    return RR_LSTM(classes=CLASSES, config=config)


def _seq_lab_net(config: CFG) -> torch.nn.Module:
    return ECG_SEQ_LAB_NET(classes=CLASSES, n_leads=N_LEADS, config=config)


def _unet(config: CFG) -> torch.nn.Module:
    return ECG_UNET(classes=CLASSES, n_leads=N_LEADS, config=config)


def _subtract_unet(config: CFG) -> torch.nn.Module:
    return ECG_SUBTRACT_UNET(classes=CLASSES, n_leads=N_LEADS, config=config)


def _linear_head_and_max_pool(config: CFG) -> None:
    config.clf.name = "linear"  # type: ignore
    config.global_pool = "max"  # type: ignore


# for each shipped model config: how the model is built from it, how it is run,
# and the other settings of it that have to be built for every key to be read
MODEL_CONFIGS: Dict[str, Tuple[Any, Any, Sequence[Any]]] = {
    "ECG_CRNN_CONFIG": (_crnn, _run_signal, ()),
    "ATI_CNN_CONFIG": (_crnn, _run_signal, ()),
    "ECG_SEQ_LAB_NET_CONFIG": (_seq_lab_net, _run_signal, ()),
    "ECG_UNET_VANILLA_CONFIG": (_unet, _run_signal, ()),
    "ECG_SUBTRACT_UNET_CONFIG": (_subtract_unet, _run_signal, ()),
    # `global_pool_size` is read with a global pooling only, and a CRF head has none
    "RR_LSTM_CONFIG": (_rr_lstm, _run_rr, (_linear_head_and_max_pool,)),
    "RR_AF_VANILLA_CONFIG": (_rr_lstm, _run_rr, ()),
    "RR_AF_CRF_CONFIG": (_rr_lstm, _run_rr, ()),
}

# the keys that no model reads, with the reason why they are kept.
# An entry is the name of a config, a pattern and a reason.  A pattern of one
# component names a key at any depth; a longer one names the keys below a node,
# component by component, with `*` standing for any text inside a component.
# A pattern stands for the key and for everything below it.
_FREQUENCY = "the frequency the config is set for, kept for `adjust_cnn_filter_lengths`; no model reads it"
_NOT_PASSED_ON = "the module builds its layers with the default initializer; the key is not passed on"
_FROM_BLOCKS = "the module takes these settings from its blocks (`block`, `stem`), not from its own level"
UNREAD_KEYS: Dict[Tuple[str, str], str] = {}
for _config in [
    "ATI_CNN_CONFIG",
    "ECG_CRNN_CONFIG",
    "ECG_SEQ_LAB_NET_CONFIG",
    "ECG_SUBTRACT_UNET_CONFIG",
    "ECG_UNET_VANILLA_CONFIG",
]:
    UNREAD_KEYS[(_config, "fs")] = _FREQUENCY
for _config in ["ECG_CRNN_CONFIG", "ECG_SEQ_LAB_NET_CONFIG", "RR_AF_CRF_CONFIG", "RR_AF_VANILLA_CONFIG", "RR_LSTM_CONFIG"]:
    UNREAD_KEYS[(_config, "attn.se.kernel_initializer")] = _NOT_PASSED_ON
for _pattern in [
    "clf.kernel_initializer",
    "cnn.resnet*.bias",
    "cnn.resnet*.increase_channels_method",
    "cnn.resnet*.kernel_initializer",
    "cnn.resnet*.kw_activation.inplace",
    "cnn.resnet_nature_comm*_se.block.attn.kernel_initializer",
    "cnn.regnet_*.block.attn.kernel_initializer",
    "cnn.resnext_50_32x4d.bias",
    "cnn.resnext_50_32x4d.increase_channels_method",
    "cnn.resnext_50_32x4d.kernel_initializer",
    "cnn.resnext_50_32x4d.kw_activation.inplace",
    "cnn.tresnet*.bias",
    "cnn.tresnet*.increase_channels_method",
    "cnn.tresnet*.kernel_initializer",
    "cnn.tresnet*.kw_activation.inplace",
    "cnn.vgg16*.activation",
    "cnn.vgg16*.kernel_initializer",
    "cnn.vgg16*.block.dilation",
    "cnn.xception*.groups",
    "cnn.mobilenet_v*.ordering",
    "cnn.mobilenet_v2.depth_multiplier",
    "cnn.mobilenet_v3.depth_multiplier",
    "cnn.multi_scopic*.activation",
    "cnn.multi_scopic*.bias",
    "cnn.multi_scopic*.kernel_initializer",
    "cnn.multi_scopic*.kw_activation.inplace",
]:
    UNREAD_KEYS[("ECG_CRNN_CONFIG", _pattern)] = _FROM_BLOCKS if _pattern.startswith("cnn.") else _NOT_PASSED_ON
for _pattern in [
    "cnn.resnet.bias",
    "cnn.resnet.increase_channels_method",
    "cnn.resnet.kernel_initializer",
    "cnn.resnet.kw_activation.inplace",
]:
    UNREAD_KEYS[("ATI_CNN_CONFIG", _pattern)] = _FROM_BLOCKS
UNREAD_KEYS[("ATI_CNN_CONFIG", "cnn.resnet.block.attn.kernel_initializer")] = _NOT_PASSED_ON
for _pattern in ["cnn.vgg16*.activation", "cnn.vgg16*.kernel_initializer"]:
    UNREAD_KEYS[("ATI_CNN_CONFIG", _pattern)] = _FROM_BLOCKS
UNREAD_KEYS[("ECG_CRNN_CONFIG", "cnn.resnet_leadwise.expansion")] = _FROM_BLOCKS
UNREAD_KEYS[("ECG_CRNN_CONFIG", "cnn.resnet_stanford.block.increase_channels_at")] = (
    "the Stanford block reads neither this key nor the next one"
)
UNREAD_KEYS[("ECG_CRNN_CONFIG", "cnn.resnet_stanford.block.num_skip")] = (
    "the Stanford block reads neither this key nor the previous one"
)
UNREAD_KEYS[("ECG_CRNN_CONFIG", "clf.kernel_initializer")] = _NOT_PASSED_ON
UNREAD_KEYS[("ECG_CRNN_CONFIG", "cnn.vgg16*.block.dilation")] = "the VGG block has no dilation"
UNREAD_KEYS[("ECG_SEQ_LAB_NET_CONFIG", "clf.kernel_initializer")] = _NOT_PASSED_ON
for _pattern in [
    "cnn.multi_scopic*.activation",
    "cnn.multi_scopic*.bias",
    "cnn.multi_scopic*.kernel_initializer",
    "cnn.multi_scopic*.kw_activation.inplace",
]:
    UNREAD_KEYS[("ECG_SEQ_LAB_NET_CONFIG", _pattern)] = _FROM_BLOCKS
UNREAD_KEYS[("RR_AF_CRF_CONFIG", "global_pool_size")] = "a CRF head predicts a sequence, so the global pooling is always off"


def _items(node: Any) -> Sequence[Tuple[str, Any]]:
    """The string keys of a config node and their values."""
    if isinstance(node, CFG):
        return [(str(key), dict.__getitem__(node, key)) for key in node.keys()]
    if isinstance(node, dict):
        return [(str(key), value) for key, value in node.items()]
    return []


def _leaves(node: Any, path: Tuple[str, ...] = ()) -> Sequence[Tuple[str, ...]]:
    """The paths of the leaf keys below a config node, as tuples."""
    out = []
    for key, value in _items(node):
        if isinstance(value, (CFG, dict)):
            out.extend(_leaves(value, path + (key,)))
        else:
            out.append(path + (key,))
    return out


def _selectors(node: CFG, path: Tuple[str, ...] = ()) -> Sequence[Tuple[Tuple[str, ...], Sequence[str]]]:
    """The nodes that choose one of their config children by their ``name`` key.

    Returns the path of each such node, and the keys of its config children.
    """
    out = []
    children = [key for key, value in _items(node) if isinstance(value, CFG)]
    name = dict.__getitem__(node, "name") if "name" in node else None
    if children and isinstance(name, str):
        out.append((path, children))
    for key in children:
        out.extend(_selectors(dict.__getitem__(node, key), path + (key,)))
    return out


def _tree(
    node: CFG, path: Tuple[str, ...] = (), out: Optional[List[Tuple[CFG, Tuple[str, ...]]]] = None
) -> List[Tuple[CFG, Tuple[str, ...]]]:
    """Every config node of a tree, with its path."""
    out = [] if out is None else out
    out.append((node, path))
    for key, value in _items(node):
        if isinstance(value, CFG):
            _tree(value, path + (key,), out)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, CFG):
                    _tree(item, path + (key,), out)
    return out


def _get(config: CFG, path: Sequence[str]) -> Any:
    node = config
    for key in path:
        node = dict.__getitem__(node, key)
    return node


def _set(config: CFG, path: Sequence[str], value: Any) -> None:
    dict.__setitem__(_get(config, path[:-1]), path[-1], value)


def _nested_configs(value: Any) -> Sequence[CFG]:
    """The config nodes that are the value of a key, or the items of such a value."""
    if isinstance(value, CFG):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, CFG)]
    return []


def _named_after(config: CFG, name: Optional[str], keys: Set[str]) -> Optional[Tuple[str, ...]]:
    """The node of a config named after a module, of which the module received all the keys."""
    if name is None:
        return None
    candidates = [
        path for node, path in _tree(config) if path and name in path[-1].lower() and keys <= {str(key) for key in node.keys()}
    ]
    if not candidates:
        return None
    exact = [path for path in candidates if path[-1].lower() == name]
    return max(exact or candidates, key=len)


def _consistent(config: CFG, root: CFG, path: Tuple[str, ...]) -> bool:
    """Whether the keys of a config are those of the node it would be placed at."""
    own = {str(key) for key, _ in _items(_get(config, path))}
    keys = {str(key) for key, _ in _items(root)}
    return not own or len(keys & own) >= max(1, int(0.8 * len(own)))


class _Handoff:
    """A config subtree that was unpacked into the constructor of a module built from a registry."""

    def __init__(self, name: Optional[str], subtree: Dict[str, Any], module: Any) -> None:
        self.name = name
        self.subtree = subtree
        self.path: Optional[Tuple[str, ...]] = None  # where the subtree sat in the model config
        self.keys: Set[str] = set()
        # the keyword arguments that are parameters of the module itself (e.g. `in_channels`), not config keys
        parameters = inspect.signature(type(module).__init__).parameters
        self.parameters = {
            key for key, value in parameters.items() if value.kind not in (value.VAR_KEYWORD, value.VAR_POSITIONAL)
        }
        self.keys = set(subtree) - self.parameters - {"self"}
        config = getattr(module, "config", None)
        self.config = config if isinstance(config, CFG) else None
        self.module = module


class _Build:
    """What was read from the config in one build of a model."""

    def __init__(self, config: CFG, model: torch.nn.Module) -> None:
        self.config = config
        self.model_class = type(model).__name__
        self.read: Set[Tuple[str, ...]] = set()  # paths of the keys that were read
        self.unjudged: Set[Tuple[str, ...]] = set()  # nodes taken as a whole in a way that can not be followed
        self.judged: Dict[Tuple[str, ...], str] = {}  # subtrees handed to a module whose config was followed -> the module


class _ReadRecorder:
    """Records the keys that are read from `CFG` nodes while it is active."""

    def __init__(self) -> None:
        self.reads: Set[Tuple[int, str]] = set()  # id of the node, key
        self.origins: Dict[int, int] = {}  # id of a copy -> id of the node it was copied from
        self.handoffs: List[_Handoff] = []
        self.made: List[CFG] = []  # the configs made while recording, by the constructor or by copying
        self.whole: Set[int] = set()  # id of a node all of which was taken, e.g. by iterating it
        self.paths: Dict[int, Tuple[str, ...]] = {}  # id of a config node -> its path in the model config

    def _note(self, node: Any, key: Any) -> None:
        if not isinstance(node, CFG) or not isinstance(key, str):
            return
        if sys._getframe(2).f_code.co_filename == _CFG_FILE:
            return  # `CFG` merging, copying or printing itself is not a model reading a key
        if key in _WHOLE_NODE:
            self.whole.add(id(node))
            return
        if key in _NOT_A_READ or (key.startswith("__") and key.endswith("__")):
            return
        self.reads.add((id(node), key))

    def __enter__(self) -> "_ReadRecorder":
        recorder = self
        self._had_getitem = "__getitem__" in CFG.__dict__
        self._getitem = CFG.__dict__.get("__getitem__")
        self._deepcopy = CFG.__dict__["__deepcopy__"]
        self._init = CFG.__init__
        self._build = Registry.build

        def __getattribute__(obj, name):
            if not isinstance(obj, CFG):
                return object.__getattribute__(obj, name)
            if name == "get":

                def get(key, default=None):
                    recorder._note(obj, key)
                    return dict.get(obj, key, default)

                return get
            if name == "pop":

                def pop(key, *default):
                    recorder._note(obj, key)
                    return dict.pop(obj, key, *default)

                return pop
            recorder._note(obj, name)
            return object.__getattribute__(obj, name)

        def __getitem__(obj, key):
            recorder._note(obj, key)
            return dict.__getitem__(obj, key)

        def __deepcopy__(obj, memo):
            new = recorder._deepcopy(obj, memo)
            recorder.origins[id(new)] = id(obj)
            recorder.made.append(new)
            return new

        def __init__(obj, *args, **kwargs):
            recorder._init(obj, *args, **kwargs)
            recorder.made.append(obj)

        def build(registry, config, **kwargs):
            module = recorder._build(registry, config, **kwargs)
            unpacked = {str(key): value for key, value in (config.items() if isinstance(config, dict) else []) if key != "name"}
            unpacked.update({str(key): value for key, value in kwargs.items()})
            if unpacked:
                name = config if isinstance(config, str) else config.get("name")
                recorder.handoffs.append(_Handoff(str(name).lower() if name is not None else None, unpacked, module))
            return module

        CFG.__getattribute__ = __getattribute__
        CFG.__getitem__ = __getitem__
        CFG.__deepcopy__ = __deepcopy__
        CFG.__init__ = __init__
        Registry.build = build
        return self

    def __exit__(self, *exc) -> None:
        del CFG.__getattribute__
        if self._had_getitem:
            CFG.__getitem__ = self._getitem
        else:
            del CFG.__getitem__
        CFG.__deepcopy__ = self._deepcopy
        CFG.__init__ = self._init
        Registry.build = self._build

    def _path_of(self, node_id: int, depth: int = 0) -> Optional[Tuple[str, ...]]:
        """The path of a node, or of the node it was copied from."""
        if depth > 64:
            return None
        if node_id in self.paths:
            return self.paths[node_id]
        if node_id in self.origins:
            return self._path_of(self.origins[node_id], depth + 1)
        return None

    def _place(self, config: CFG) -> None:
        """Give a path in the model config to every config node that is tied to it by identity.

        The nodes of the model config have theirs.  A subtree a module received by
        unpacking sits where it came from: a nested config, or a list, that it
        still shares with the model config tells where.  The config a module
        keeps, and the configs it makes from what it received, sit where the
        subtree sat.  Nothing is placed by name or by content: a key must never
        look read because a config of another node was taken for it.
        """
        for node, path in _tree(config):
            self.paths[id(node)] = path
        holders: Dict[int, List[Tuple[Tuple[str, ...], str]]] = {}  # id of a list in the model config -> where it is held
        for node, path in _tree(config):
            for key, value in _items(node):
                if isinstance(value, (list, tuple)):
                    holders.setdefault(id(value), []).append((path, key))

        def where_from(mapping: Any) -> Optional[Tuple[str, ...]]:
            """The path of the config node a mapping was unpacked from, if it can be told."""
            for _, value in _items(mapping):
                nested = [item for item in _nested_configs(value) if id(item) in self.paths]
                if nested:
                    return self.paths[id(nested[0])][:-1]
            votes = set()
            for key, value in _items(mapping):
                if isinstance(value, (list, tuple)):
                    votes.update(path for path, held_key in holders.get(id(value), []) if held_key == key)
            return votes.pop() if len(votes) == 1 else None

        def put(root: CFG, path: Tuple[str, ...]) -> None:
            for node, rel_path in _tree(root):
                self.paths.setdefault(id(node), path + rel_path)

        for handoff in self.handoffs:
            path = where_from(handoff.subtree) or _named_after(config, handoff.name, handoff.keys)
            handoff.path = path
            if path is not None and handoff.config is not None and _consistent(config, handoff.config, path):
                put(handoff.config, path)
        placed = set()
        grown = True
        while grown:
            grown = False
            for root in self.made:
                if id(root) in placed or self._path_of(id(root)) is not None:
                    continue  # already placed, or a copy of a node that is placed
                path = where_from(root)
                if path is not None:
                    put(root, path)
                    placed.add(id(root))
                    grown = True

    def read_keys(self, config: CFG, model: torch.nn.Module) -> _Build:
        """What was read from a model config in the build."""
        self._place(config)
        build = _Build(config, model)
        for node_id, key in self.reads:
            path = self._path_of(node_id)
            if path is not None:
                build.read.add(path + (key,))
        for handoff in self.handoffs:
            if handoff.path is None:
                continue
            if handoff.config is None:
                build.unjudged.add(handoff.path)
                continue
            build.judged[handoff.path] = type(handoff.module).__name__
            # the keys the module took as parameters of its constructor (e.g. `reduction` of the SE block)
            build.read.update(handoff.path + (key,) for key in set(handoff.subtree) & handoff.parameters)
        build.unjudged.update(path for path in (self._path_of(node_id) for node_id in self.whole) if path is not None)
        return build


def _variants(config_name: str) -> Sequence[Tuple[CFG, Tuple[str, ...]]]:
    """The shipped config with, for each, the path of the alternative it selects and nothing else.

    A shipped config is returned first, then a copy of it with each other
    setting of it that has to be built, then a copy with each alternative of
    each selector selected in turn.
    """
    _, _, variants = MODEL_CONFIGS[config_name]
    shipped = deepcopy(getattr(model_configs, config_name))
    out = [(shipped, ())]
    for variant in variants:
        config = deepcopy(shipped)
        variant(config)
        out.append((config, ()))
    for path, alternatives in _selectors(shipped):
        for alternative in alternatives:
            if dict.__getitem__(_get(shipped, path), "name") == alternative:
                continue
            config = deepcopy(shipped)
            dict.__setitem__(_get(config, path), "name", alternative)
            out.append((config, path + (alternative,)))
    return out


def _record(config_name: str) -> Tuple[List[_Build], Dict[str, List[Tuple[str, ...]]]]:
    """Builds the model from every variant of a shipped config, and records what each build read.

    Also returns the alternatives that can not be built, with the reason.
    """
    builds = []
    unbuildable: Dict[str, List[Tuple[str, ...]]] = {}
    for config, selected in _variants(config_name):
        try:
            builds.append(_record_build(config_name, config))
            continue
        except Exception as exc:  # an alternative that can not be built reads nothing
            first_line = str(exc).splitlines()[0] if str(exc) else ""
            reason = f"`{'.'.join(selected[:-1])}.name = {selected[-1]!r}` can not be built: {exc.__class__.__name__} {first_line[:60]}"
            unbuildable.setdefault(reason, []).extend(selected[:-1] + leaf for leaf in _leaves(_get(config, selected[:-1])))
    return builds, unbuildable


def _record_build(config_name: str, config: CFG) -> _Build:
    """Builds the model from a config and records what the build read from it."""
    build, run, _ = MODEL_CONFIGS[config_name]
    with _ReadRecorder() as recorder:
        model = build(deepcopy(config)).eval()
        with torch.no_grad():
            run(model)
    return recorder.read_keys(model.config, model)


def _unread(path: Tuple[str, ...], build: _Build) -> bool:
    """Whether a key was read by nothing in a build, so far as the recorder can tell.

    When the node that holds the key was never reached, nothing read the key.
    When the other keys of that node were read one by one, the key was skipped.
    When the node was taken as a whole, it was handed to a module or iterated:
    the key is known to be unread only when the config of the module was
    followed, and never when the node was iterated.
    """
    if path in build.read:
        return False
    if path[:-1] in build.judged:
        return True  # handed to a module whose config was followed, which did not read it
    if path[:-1] in build.unjudged:
        return False  # taken as a whole in a way that can not be followed
    holders = {item[:-1] for item in build.read}  # the nodes one of whose keys was read
    if path[:-1] not in build.read and path[:-1] not in holders:
        return True  # the node that holds the key was never reached
    if path[:-1] in holders:
        return True  # other keys of the node were read one by one, this one was not
    return False


def _reached(path: Tuple[str, ...], build: _Build) -> bool:
    """Whether a config node was reached in a build."""
    return path in build.read or path in {item[:-1] for item in build.read}


def _perturbed(value: Any) -> Any:
    """Another value of the same kind, for the model to notice."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 1.5 + 0.1
    if isinstance(value, str):
        return value + "_changed"
    if isinstance(value, (list, tuple)):
        return type(value)(_perturbed(item) for item in value)
    if value is None:
        return 1
    return value  # can not be changed


def _fingerprint(config_name: str, config: CFG) -> str:
    """A digest of the model built from a config: its structure, parameters and output.

    The random seed is set first, so that two builds that are told the same
    things come out the same.
    """
    build, run, _ = MODEL_CONFIGS[config_name]
    torch.manual_seed(20251217)
    model = build(deepcopy(config)).eval()
    with torch.no_grad():
        out = run(model)
    digest = hashlib.sha256(repr(model).encode())

    def soak(value: Any) -> None:
        if torch.is_tensor(value):
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.reshape(-1)[:2048].to(torch.float64).numpy().tobytes())
        elif isinstance(value, (list, tuple)):
            for item in value:
                soak(item)
        elif isinstance(value, dict):
            for item in value.values():
                soak(item)

    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        soak(tensor)
    soak(out)
    return digest.hexdigest()


def _consumer(path: Tuple[str, ...], build: _Build) -> Tuple[str, ...]:
    """What tells keys apart that may be judged differently.

    Inside a subtree that went to a module built from a registry, keys that sit
    at the same depth below the subtree, under a node of the same name, and
    have the same name go through the same code of the module, so what goes
    for one of them goes for the others, also from one alternative of a config
    to another.  The depth keeps the keys of a block apart from those of the
    module itself.  Elsewhere the module that reads the key is not known, and
    every key is judged for itself.
    """
    holders = [held for held in build.judged if len(held) < len(path) and path[: len(held)] == held]
    if holders:
        held = max(holders, key=len)
        return (build.judged[held], len(path) - len(held), *path[-2:])
    return path


class _Noticer:
    """Tells whether a model notices a change of the value of a key of its config."""

    def __init__(self) -> None:
        self.verdicts: Dict[Tuple[str, ...], bool] = {}
        self.anchors: Dict["_Build", str] = {}  # the build -> the fingerprint of its model as configured

    def __call__(self, config_name: str, build: _Build, path: Tuple[str, ...]) -> bool:
        group = _consumer(path, build)
        if group not in self.verdicts:
            if build not in self.anchors:
                self.anchors[build] = _fingerprint(config_name, build.config)
            changed = deepcopy(build.config)
            _set(changed, path, _perturbed(_get(build.config, path)))
            try:
                self.verdicts[group] = _fingerprint(config_name, changed) != self.anchors[build]
            except Exception:
                self.verdicts[group] = True  # the changed value broke the build, so the model was told
        return self.verdicts[group]


def _depth_reached(path: Tuple[str, ...], build: _Build) -> int:
    """How deep into a path the model reached in a build."""
    reached = build.read | {item[:-1] for item in build.read}
    return max((len(prefix) for prefix in reached if path[: len(prefix)] == prefix), default=0)


def _read_by_nothing(path: Tuple[str, ...], builds: Sequence[_Build], config_name: str, noticer: "_Noticer") -> bool:
    """Whether a key of a shipped config is read by nothing.

    The builds in which the model came closest to the node of the key are the
    ones to look at: there the key has to be a suspect for the recorder, and
    the model has to come out the same when the value of the key is changed.
    A node that no build reached is judged in the build of the config as shipped.
    """
    depths = [_depth_reached(path[:-1], build) for build in builds]
    closest = [build for build, depth in zip(builds, depths) if depth == max(depths)]
    if max(depths) == 0 and len(path) > 1:
        closest = builds[:1]  # no build came near the node: the build of the config as shipped tells
    for build in closest:
        if not _unread(path, build) or noticer(config_name, build, path):
            return False
    return True


def _listed(config_name: str, path: Tuple[str, ...]) -> Optional[str]:
    """The reason a key is listed as read by nothing, or None if it is not listed."""
    for (name, pattern), reason in UNREAD_KEYS.items():
        components = pattern.split(".")
        if name != config_name or len(path) < len(components):
            continue
        if len(components) == 1:
            if path[-1] == pattern:
                return reason
        elif all(fnmatch.fnmatchcase(part, component) for part, component in zip(path, components)):
            return reason
    return None


def _leaves_matching(config_name: str, pattern: str) -> Sequence[Tuple[str, ...]]:
    """The leaf keys of a shipped config that a pattern of :data:`UNREAD_KEYS` stands for."""
    components = pattern.split(".")
    return [
        path
        for path in _leaves(getattr(model_configs, config_name))
        if len(components) == 1
        and path[-1] == pattern
        or len(components) > 1
        and len(path) >= len(components)
        and all(fnmatch.fnmatchcase(part, component) for part, component in zip(path, components))
    ]


@torch.no_grad()
def test_a_key_read_by_nothing_is_found():
    """A key that the model does not read is found, where it sits in the config; its rightly spelt sibling is not."""
    noticer = _Noticer()
    for config_name, injected, sibling in [
        ("ATI_CNN_CONFIG", ("rnn", "lstm", "dropout"), "dropouts"),
        ("ECG_CRNN_CONFIG", ("cnn", "resnet_nature_comm_bottle_neck", "filter_length"), "filter_lengths"),
        ("ECG_CRNN_CONFIG", ("cnn", "resnet_nature_comm_bottle_neck", "block", "activationn"), "activation"),
        ("RR_LSTM_CONFIG", ("lstm", "dropout"), "dropouts"),
    ]:
        config = deepcopy(getattr(model_configs, config_name))
        _set(config, injected, 0.2)
        recorded = [_record_build(config_name, config)]
        assert _read_by_nothing(injected, recorded, config_name, noticer), (config_name, injected)
        assert not _read_by_nothing(injected[:-1] + (sibling,), recorded, config_name, noticer), (
            config_name,
            injected,
            sibling,
        )


def _read_by_nothing_for_sure(path: Tuple[str, ...], builds: Sequence[_Build], config_name: str, noticer: "_Noticer") -> bool:
    """Whether nothing reads a key, whichever way: not the recorder, and not the model when the key is changed.

    This is what the keys listed in :data:`UNREAD_KEYS` have to satisfy, and it
    does not need the recorder to have suspected the key first.
    """
    if any(path in build.read for build in builds):
        return False
    depths = [_depth_reached(path[:-1], build) for build in builds]
    closest = [build for build, depth in zip(builds, depths) if depth == max(depths)]
    if max(depths) == 0 and len(path) > 1:
        closest = builds[:1]
    return not any(noticer(config_name, build, path) for build in closest)


@torch.no_grad()
def test_every_config_key_is_read():
    noticer = _Noticer()
    unread: Dict[str, str] = {}
    for config_name in MODEL_CONFIGS:
        builds, unbuildable = _record(config_name)
        for path in _leaves(getattr(model_configs, config_name)):
            if _listed(config_name, path) is not None:
                continue
            if _read_by_nothing(path, builds, config_name, noticer):
                reason = next((reason for reason, paths in unbuildable.items() if path in paths), "read by nothing")
                unread[f"{config_name}.{'.'.join(path)}"] = reason
        # every listed key exists, and is read by nothing indeed
        for (name, pattern), _ in UNREAD_KEYS.items():
            if name != config_name:
                continue
            leaves = _leaves_matching(config_name, pattern)
            assert leaves, (config_name, pattern, "matches no key of the config")
            for path in leaves:
                assert _read_by_nothing_for_sure(path, builds, config_name, noticer), (
                    config_name,
                    pattern,
                    ".".join(path),
                    "is read, so it does not belong in the list",
                )
    assert unread == {}, "\n".join(f"{path}: {reason}" for path, reason in sorted(unread.items()))
