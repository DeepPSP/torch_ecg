""" """

import os
import random
import re
import tempfile
import warnings
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, MutableMapping, Optional, Tuple, Union

import numpy as np
import torch

__all__ = [
    "CFG",
    "DEFAULTS",
]


_CACHE_DISABLED = False


def _resolve_cache_root() -> Path:
    """Resolve the package cache root without propagating filesystem errors.

    Cache-directory discovery must never fail the import because no home
    directory can be determined (``HOME`` unset for a UID without a
    ``/etc/passwd`` entry, as occurs in minimal container images), or because
    no permanent cache location is writable.  Candidates are tried in order:
    ``TORCH_ECG_CACHE_DIR``, ``XDG_CACHE_HOME/torch_ecg``,
    ``<home>/.cache/torch_ecg``, then a UID-labelled temporary directory
    (created with restrictive permissions by ``tempfile.mkdtemp``); a
    non-persistent sentinel path is the last resort, setting the
    module-level ``_CACHE_DISABLED`` flag.  The no-failure guarantee is
    import-scoped: the import sequence creates nothing in the disabled
    state, while features that create cache subdirectories on demand (file
    loggers, checkpoints, database downloads) are not gated by the flag.
    Exactly one ``RuntimeWarning`` is emitted when a fallback directory is
    selected; as with any warning, it surfaces as an error under
    warnings-as-error settings.

    Returns
    -------
    pathlib.Path
        A usable cache root; path-like under all circumstances, so that the
        module-level constants derived from it keep serving their consumers.

    """
    global _CACHE_DISABLED
    candidates = []
    env_dir = os.environ.get("TORCH_ECG_CACHE_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    xdg_dir = os.environ.get("XDG_CACHE_HOME")
    if xdg_dir:
        candidates.append(Path(xdg_dir) / "torch_ecg")
    try:
        candidates.append(Path("~").expanduser() / ".cache" / "torch_ecg")
    except (RuntimeError, OSError):
        # no home directory determinable (e.g. HOME unset for a UID without
        # a passwd entry); try the remaining candidates instead
        pass
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / f".write-probe-{os.getpid()}"
            probe.touch()
            probe.unlink()
        except OSError:
            continue
        return candidate
    uid = os.getuid() if hasattr(os, "getuid") else "windows"
    try:
        fallback = Path(tempfile.mkdtemp(prefix=f"torch_ecg-{uid}-"))
    except OSError:
        # no writable filesystem at all: return a path-like sentinel
        # placeholder that the import sequence never creates -- mkdir'ing it
        # would succeed for a root process on a writable root filesystem
        # (root containers) and pollute the filesystem root -- and whose
        # construction performs no filesystem access
        # (`tempfile.gettempdir()` may itself raise in such an environment)
        warnings.warn(
            "No writable cache directory found; the package cache is disabled "
            "at import time for this process. Set TORCH_ECG_CACHE_DIR to a "
            "writable path to enable it. Features that create cache "
            "subdirectories on demand (file loggers, checkpoints, database "
            "downloads) are not gated by this state.",
            RuntimeWarning,
        )
        _CACHE_DISABLED = True
        return Path(os.sep) / f"torch_ecg-cache-disabled-{uid}"
    warnings.warn(
        "No permanent cache directory is writable; using the temporary "
        "directory (its contents will not survive the process). Set "
        "TORCH_ECG_CACHE_DIR to a writable path for a persistent cache.",
        RuntimeWarning,
    )
    return fallback


_PACKAGE_CACHE = _resolve_cache_root()
_DATA_CACHE = _PACKAGE_CACHE / "data"
if not _CACHE_DISABLED:
    try:
        _DATA_CACHE.mkdir(parents=True, exist_ok=True)
    except OSError:
        # the cache root passed the write probe moments before; treat any
        # late failure the same way: degrade at use time, not at import
        pass


# keys that would shadow the `dict` API, or a method of `CFG` that
# extends it, when written onto a `CFG` via either the attribute or the
# item interface
_RESERVED_KEYS = frozenset(
    {
        "clear",
        "copy",
        "fromkeys",
        "get",
        "items",
        "keys",
        "pop",
        "popitem",
        "setdefault",
        "todict",
        "update",
        "values",
    }
)


def _unshare(config: "CFG") -> None:
    """Replace each nested config of `config` by a copy of it, recursively; the values inside are shared.

    :meth:`CFG.update` merges into the nested configs, so a config that is
    merged into must not share them with another one.
    """
    for key, value in config.items():
        if isinstance(value, CFG):
            copied = value.copy()
            _unshare(copied)
            config[key] = copied


class CFG(dict):
    """This class is created in order to renew the :meth:`update` method,
    to fit the hierarchical structure of configurations.

    Examples
    --------
    >>> c = CFG(hehe={"a": 1, "b": 2})
    >>> c.update(hehe={"a": [-1]})
    >>> c
    {'hehe': {'a': [-1], 'b': 2}}
    >>> c.update(hehe={"c": -10})
    >>> c
    {'hehe': {'a': [-1], 'b': 2, 'c': -10}}
    >>> c.hehe.pop("a")
    [-1]
    >>> c
    {'hehe': {'b': 2, 'c': -10}}

    """

    __name__ = "CFG"

    def __init__(self, *args, **kwargs) -> None:
        if len(args) > 1:
            raise TypeError(f"expected at most 1 arguments, got {len(args)}")
        elif len(args) == 1:
            d = args[0]
            assert isinstance(d, MutableMapping)
        else:
            d = {}
        if kwargs:
            d.update(**kwargs)
        for k, v in d.items():
            # try:
            #     setattr(self, k, v)
            # except Exception:
            #     dict.__setitem__(self, k, v)
            if isinstance(k, str) and k.isidentifier():
                setattr(self, k, v)
            else:
                dict.__setitem__(self, k, v)
        # Class attributes
        exclude_fields = ["update", "pop", "clear", "popitem", "setdefault", "copy", "todict"]
        for k in self.__class__.__dict__:
            if not (k.startswith("__") and k.endswith("__")) and k not in exclude_fields:
                setattr(self, k, getattr(self, k))

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _RESERVED_KEYS:
            raise ValueError(
                f"key `{name}` is reserved by the dict API of `CFG` and would shadow it; " f"please use a different key"
            )
        # NOTE nested values are always converted with the base `CFG` class,
        # NOT with `self.__class__`: subclasses may override `__init__` with
        # stricter contracts (e.g. `BaseOutput` asserts its required fields),
        # and routing a plain nested dict through the subclass constructor
        # used to crash those subclasses (see the former `_KNOWN_ISSUES` in
        # components/outputs.py)
        if isinstance(value, (list, tuple)):
            value = [CFG(x) if isinstance(x, dict) and not isinstance(x, CFG) else x for x in value]
        elif isinstance(value, dict) and not isinstance(value, CFG):
            value = CFG(value)

        if isinstance(name, str) and name.isidentifier():
            super().__setattr__(name, value)
        super().__setitem__(name, value)

    __setitem__ = __setattr__

    def __getattr__(self, name: str) -> Any:
        """Called only when regular attribute lookup fails.

        Implements the lazy ``device`` of ``DEFAULTS``: probing the CUDA
        driver at import time costs time in every Python 3.14+
        multiprocessing worker (forkserver/spawn re-import the package)
        and freezes the device before ``CUDA_VISIBLE_DEVICES`` could be
        set; the first ``DEFAULTS.device`` access detects and caches it.
        """
        if name == "device":
            value = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            # cache through both views (attribute and dict item), like a
            # regular `__setattr__` would; primitives avoid re-entering
            # the conversion logic above
            object.__setattr__(self, name, value)
            dict.__setitem__(self, name, value)
            return value
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        """Delete a key together with its attribute, as :meth:`__setattr__` sets them together.

        Without it, ``del config.key`` removed the attribute only, so that
        ``config.key`` raised :class:`AttributeError` while the key stayed,
        and ``**config`` went on passing it on.
        """
        present = dict.__contains__(self, name)
        if present:
            dict.__delitem__(self, name)
        try:
            object.__delattr__(self, name)
        except AttributeError:
            if not present:
                raise

    def __delitem__(self, key: Any) -> None:
        """Delete a key together with its attribute, as :meth:`__delattr__` does."""
        if not dict.__contains__(self, key):
            raise KeyError(key)
        dict.__delitem__(self, key)
        if isinstance(key, str):
            try:
                object.__delattr__(self, key)
            except AttributeError:
                # the key has no attribute: it is not an identifier, or it was set through the dict view alone
                pass

    def clear(self) -> None:
        """Remove all items, their attributes with them."""
        for key in list(dict.keys(self)):
            del self[key]

    def popitem(self) -> Tuple[Any, Any]:
        """Remove the last item, its attribute with it."""
        if dict.__len__(self) == 0:
            raise KeyError("dictionary is empty")
        key = list(dict.keys(self))[-1]
        value = self[key]
        del self[key]
        return key, value

    def setdefault(self, key: Any, default: Optional[Any] = None) -> Any:
        """Return the value of `key`, setting it to `default` first when `key` is missing."""
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other: MutableMapping) -> "CFG":
        """``config |= other``, like :meth:`update`."""
        self.update(other)
        return self

    def __or__(self, other: dict) -> "CFG":
        """``config | other``: a new config that holds the config, updated with `other` as ``|=`` updates it.

        Nested configs are merged key by key. The new config holds copies
        of the nested configs; the other values are shared with the
        operands, as ``dict | dict`` shares them.

        With a mapping that is not a :class:`dict`, a
        :class:`collections.UserDict` for one, that mapping handles ``|``
        itself, and the result is not a :class:`CFG`.

        .. versionchanged:: 0.0.34
            Returns a :class:`CFG` instead of a plain :class:`dict`.
        """
        if not isinstance(other, dict):
            return NotImplemented
        new = self.copy()
        _unshare(new)
        new.update(other)
        _unshare(new)
        return new

    def __ror__(self, other: dict) -> "CFG":
        """``other | config``: a new config that holds `other`, updated with the config as :meth:`__or__` updates it.

        With another subclass of :class:`dict` on the left, an
        :class:`collections.OrderedDict` for one, that class handles ``|``
        itself, and the result is not a :class:`CFG`.

        .. versionchanged:: 0.0.34
            Returns a :class:`CFG` instead of a plain :class:`dict`.
        """
        if not isinstance(other, dict):
            return NotImplemented
        new = self.__class__.__new__(self.__class__)
        new.update(other)
        return new | self

    def update(self, new_cfg: Optional[MutableMapping] = None, **kwargs: Any) -> None:  # type: ignore
        """The new hierarchical update method.

        Parameters
        ----------
        new_cfg : MutableMapping, optional
            The new configuration, by default None.
            New values recursively override old ones.
        **kwargs : dict, optional
            Key value pairs, by default None.

        """
        _new_cfg = new_cfg or CFG()
        if len(kwargs) > 0:  # avoid RecursionError
            _new_cfg.update(kwargs)
        for k in _new_cfg:
            if isinstance(_new_cfg[k], MutableMapping) and k in self:
                if isinstance(self[k], MutableMapping):
                    self[k].update(_new_cfg[k])
                else:  # for example, self[k] is `None`
                    # deepcopy, so that the updated config does not share
                    # (mutable) values with the config it was updated from
                    self[k] = deepcopy(_new_cfg[k])
            else:
                try:
                    setattr(self, k, _new_cfg[k])
                except TypeError:
                    # non-str keys cannot go through `setattr`
                    dict.__setitem__(self, k, _new_cfg[k])

    def pop(self, key: str, default: Optional[Any] = None) -> Any:
        """The updated pop method.

        Parameters
        ----------
        key : str
            The key to pop.
        default : Any, optional
            The default value, by default None.

        """
        if key in self:
            value = self[key]
            del self[key]  # the key and its attribute together
            return value
        return default

    def __repr__(self) -> str:
        return repr(
            {k: (v if not callable(v) else f"<callable: {getattr(v, '__name__', type(v).__name__)}>") for k, v in self.items()}
        )

    def __str__(self) -> str:
        return str(
            {k: (v if not callable(v) else f"<callable: {getattr(v, '__name__', type(v).__name__)}>") for k, v in self.items()}
        )

    def copy(self) -> "CFG":
        """A shallow copy that is a :class:`CFG` again, with both views of the original.

        The values, the nested configs included, are shared with the
        original, as with :meth:`dict.copy`; :func:`copy.deepcopy` makes
        an independent config.

        .. versionchanged:: 0.0.34
            Returns a :class:`CFG` instead of a plain :class:`dict`, whose
            keys had lost their attributes.
        """
        # bypass `__init__` (subclasses may have stricter constructors),
        # and carry over both views as they are
        new = self.__class__.__new__(self.__class__)
        dict.update(new, self)
        new.__dict__.update(self.__dict__)
        return new

    def todict(self) -> dict:
        """The config as a plain :class:`dict`, the nested configs included.

        A nested :class:`dict` becomes a plain :class:`dict` in the same
        way, a list or a tuple of them a list or a tuple of such dicts;
        the other values are passed on as they are, arrays and functions
        for example. A library that takes plain data, ``yaml.safe_dump``
        for one, accepts the result, where it refuses a :class:`CFG`.

        .. versionadded:: 0.0.34
        """

        def plain(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, list):
                return [plain(item) for item in value]
            if isinstance(value, tuple):
                return tuple(plain(item) for item in value)
            return value

        return plain(self)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "CFG":
        # bypass `__init__` (subclasses may have stricter constructors,
        # e.g. `BaseOutput` asserts required fields) and rebuild both views
        # (dict items + mirrored attributes) explicitly; `id(self)` is
        # registered in `memo` first, so cyclic references are safe
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        for k, v in self.items():
            dict.__setitem__(new, deepcopy(k, memo), deepcopy(v, memo))
        for k, v in self.__dict__.items():
            object.__setattr__(new, k, deepcopy(v, memo))
        return new


@dataclass
class DTYPE:
    """
    A dataclass to store the dtype information.

    Attributes
    ----------
    STR : str
        The string representation of the dtype.
    NP : np.dtype
        The numpy dtype.
    TORCH : torch.dtype
        The torch dtype.
    INT : int
        The int representation of the dtype, mainly used for `wfdb.rdrecord`.

    Examples
    --------
    >>> dtype = DTYPE("int16")
    >>> dtype
    DTYPE(STR='int16', NP=dtype('int16'), TORCH=torch.int16, INT=16)

    """

    STR: str
    NP: np.dtype = None  # type: ignore
    TORCH: torch.dtype = None  # type: ignore
    INT: int = None  # int representation of the dtype, mainly used for `wfdb.rdrecord`  # type: ignore

    def __post_init__(self) -> None:
        """check consistency"""
        if self.NP is None:
            self.NP = np.dtype(self.STR)
        if self.TORCH is None:
            self.TORCH = getattr(torch, self.STR)
        if self.INT is None:
            self.INT = int(re.search("\\d+", self.STR).group(0))  # type: ignore
        assert all(
            [
                self.NP == getattr(np, self.STR),
                self.TORCH == getattr(torch, self.STR),
                self.INT == int(re.search("\\d+", self.STR).group(0)),  # type: ignore
            ]
        ), "inconsistent dtype"

    @property
    def PRECISION(self) -> int:
        return self.INT


FLOAT16 = DTYPE("float16")
FLOAT32 = DTYPE("float32")
FLOAT64 = DTYPE("float64")
INT8 = DTYPE("int8")
INT16 = DTYPE("int16")
INT32 = DTYPE("int32")
INT64 = DTYPE("int64")


DEFAULTS = CFG()

DEFAULTS.log_dir = _PACKAGE_CACHE / "log"
DEFAULTS.checkpoints = _PACKAGE_CACHE / "checkpoints"
DEFAULTS.model_dir = _PACKAGE_CACHE / "saved_models"
DEFAULTS.working_dir = _PACKAGE_CACHE / "working_dir"
DEFAULTS.prefix = "TorchECG"

DEFAULTS.DTYPE = FLOAT32
DEFAULTS.DTYPE.TORCH = torch.float32  # torch.float64, torch.float16
DEFAULTS.str_dtype = str(DEFAULTS.DTYPE.TORCH).replace("torch.", "")
DEFAULTS.np_dtype = np.dtype(DEFAULTS.str_dtype)
DEFAULTS.dtype = DEFAULTS.DTYPE.TORCH

# `device` is NOT set eagerly here on purpose: see `CFG.__getattr__` for the
# lazy detection, which keeps `import torch_ecg` free of CUDA driver probes.
DEFAULTS.eps = 1e-7

DEFAULTS.SEED = 42
DEFAULTS.RNG = np.random.default_rng(seed=DEFAULTS.SEED)
DEFAULTS.RNG_sample = partial(DEFAULTS.RNG.choice, replace=False, shuffle=False)
DEFAULTS.RNG_randint = partial(DEFAULTS.RNG.integers, endpoint=True)


def set_seed(seed: int) -> None:
    """
    Set the seed of all random number generators:
    the :class:`numpy.random.Generator` ``DEFAULTS.RNG``,
    the global ``random`` and ``numpy.random`` states,
    and the ``torch`` (CPU and CUDA) seeds.

    Parameters
    ----------
    seed : int
        The seed to be set.

    """

    DEFAULTS.SEED = seed
    DEFAULTS.RNG = np.random.default_rng(seed=seed)
    DEFAULTS.RNG_sample = partial(DEFAULTS.RNG.choice, replace=False, shuffle=False)
    DEFAULTS.RNG_randint = partial(DEFAULTS.RNG.integers, endpoint=True)

    random.seed(seed)
    # `DEFAULTS.RNG` is the canonical RNG of this package; the global
    # `numpy.random` state is seeded as well only because third-party
    # libraries and legacy code (e.g. scipy functions with
    # `random_state=None`) draw from the global state and know nothing
    # about `DEFAULTS.RNG`. Seeding it costs nothing and does not affect
    # the stream of `DEFAULTS.RNG` (the two are independent).
    # Legacy `np.random.seed` only accepts values in [0, 2**32 - 1], while
    # `seed` may be a full 64-bit value (e.g. derived from
    # `torch.initial_seed()`), hence the normalization below.
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


DEFAULTS.set_seed = set_seed


def change_dtype(dtype: Union[str, np.dtype, torch.dtype]) -> None:
    """
    Change the dtype of the defaults.

    Parameters
    ----------
    dtype: str or numpy.dtype or torch.dtype,
        The dtype to be set.

    """
    # fmt: off
    _dtypes = [
        "float32", "float64", "float16",
        "int32", "int64", "int16", "int8", "uint8", "long",
    ]
    # fmt: on
    if isinstance(dtype, torch.dtype):
        _dtype = str(dtype).replace("torch.", "")
    elif isinstance(dtype, np.dtype):
        _dtype = str(dtype)
    elif isinstance(dtype, str):
        _dtype = dtype
    else:  # for example, dtype=np.float64
        try:
            _dtype = dtype.__name__
        except AttributeError:
            raise TypeError(f"`dtype` must be a str or np.dtype or torch.dtype, got {type(dtype)}")
    assert _dtype in _dtypes, f"`dtype` must be one of {_dtypes}, got {_dtype}"
    DEFAULTS.DTYPE = DTYPE(_dtype)
    DEFAULTS.dtype = DEFAULTS.DTYPE.TORCH


DEFAULTS.change_dtype = change_dtype
