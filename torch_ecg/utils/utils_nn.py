"""
utilities for nn models

"""

import json
import os
import pickle
import re
import warnings
from copy import deepcopy
from itertools import chain, repeat
from math import floor
from pathlib import Path, PosixPath, WindowsPath
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from easydict import EasyDict
from numpy.typing import NDArray
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from ..cfg import CFG, DEFAULTS, DTYPE
from .download import http_get
from .misc import add_docstring, is_stdtypes, make_serializable
from .utils_data import one_hot_encode

__all__ = [
    "extend_predictions",
    "compute_output_shape",
    "compute_conv_output_shape",
    "compute_deconv_output_shape",
    "compute_maxpool_output_shape",
    "compute_avgpool_output_shape",
    "compute_sequential_output_shape",
    "compute_sequential_output_shape_docstring",
    "compute_module_size",
    "default_collate_fn",
    "compute_receptive_field",
    "adjust_cnn_filter_lengths",
    "SizeMixin",
    "CkptMixin",
]


def _get_np_dtypes():
    return [getattr(np.dtypes, dtype) for dtype in dir(np.dtypes) if dtype.endswith("DType")]


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    # fmt: off
    _safe_globals = [
        CFG, DTYPE, EasyDict,
        Path, PosixPath, WindowsPath,
        # np.core.multiarray._reconstruct,
        np.ndarray, np.dtype,
        np.float32, np.float64, np.int32, np.int64, np.uint8, np.int8,
    ] + _get_np_dtypes()
    if hasattr(np, "core"):
        _safe_globals.append(np.core.multiarray._reconstruct)  # type: ignore
    else:
        _safe_globals.append(np._core.multiarray._reconstruct)  # type: ignore
    # fmt: on

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals(_safe_globals)


def extend_predictions(
    preds: Union[Sequence, NDArray, torch.Tensor], classes: List[str], extended_classes: List[str]
) -> NDArray:
    """Extend the prediction arrays to prediction arrays in larger range of classes

    Parameters
    ----------
    preds : array_like
        Array of predictions (scalar or binary) of shape
        ``(n_records, n_classes)``,
        or categorical predictions of shape ``(n_classes,)``,
        where ``n_classes = len(classes)``.
    classes : List[str]
        Classes of the predictions of `preds`.
    extended_classes : List[str]
        A superset of `classes`.
        The predictions will be extended to this range of classes.

    Returns
    -------
    extended_preds : numpy.ndarray
        The extended array of predictions, with indices in `extended_classes`,
        of shape ``(n_records, n_classes)``, or ``(n_classes,)``.

    Examples
    --------
    .. code-block:: python

        n_records, n_classes = 10, 3
        classes = ["NSR", "AF", "PVC"]
        extended_classes = ["AF", "RBBB", "PVC", "NSR"]
        scalar_pred = torch.rand(n_records, n_classes)
        extended_pred = extend_predictions(scalar_pred, classes, extended_classes)
        bin_pred = torch.randint(0, 2, (n_records, n_classes))
        extended_pred = extend_predictions(bin_pred, classes, extended_classes)
        cate_pred = torch.randint(0, n_classes, (n_records,))
        extended_pred = extend_predictions(cate_pred, classes, extended_classes)

    """
    assert len(set(classes) - set(extended_classes)) == 0, (
        "`extended_classes` is not a superset of `classes`, "
        f"with {set(classes)-set(extended_classes)} in `classes` but not in `extended_classes`"
    )

    if isinstance(preds, Tensor):
        _preds = preds.numpy()
    else:
        _preds = np.array(preds)

    if np.ndim(_preds) == 1:  # categorical predictions
        extended_preds = one_hot_encode(_preds, len(classes))
        extended_preds = extend_predictions(extended_preds, classes, extended_classes)
        extended_preds = np.where(extended_preds == 1)[1]
        return extended_preds

    assert _preds.shape[1] == len(classes), f"`pred` indicates {_preds.shape[1]} classes, while `classes` has {len(classes)}"

    extended_preds = np.zeros((_preds.shape[0], len(extended_classes)))

    for idx, c in enumerate(classes):
        new_idx = extended_classes.index(c)
        extended_preds[..., new_idx] = _preds[..., idx]

    if np.array(preds).ndim == 1:
        extended_preds = extended_preds[0]

    return extended_preds


# utils for computing output shape
def compute_output_shape(
    layer_type: str,
    input_shape: Sequence[Union[int, None]],
    num_filters: Optional[int] = None,
    kernel_size: Union[Sequence[int], int] = 1,
    stride: Union[Sequence[int], int] = 1,
    padding: Union[Sequence[int], int] = 0,
    output_padding: Union[Sequence[int], int] = 0,
    dilation: Union[Sequence[int], int] = 1,
    channel_last: bool = False,
    asymmetric_padding: Optional[Union[Sequence[int], Sequence[Sequence[int]]]] = None,
) -> Tuple[Union[int, None], ...]:
    """Compute the output shape of a (transpose) convolution/maxpool/avgpool layer.

    This function is based on the discussion [#disc]_.

    Parameters
    ----------
    layer_type : str
        Type (conv, maxpool, avgpool, etc.) of the layer.
    input_shape : Sequence[Union[int, None]]
        Shape of an input :class:`~torch.Tensor`.
        The first dimension is the batch dimension,
        which is allowed to be `None`.
    num_filters : int, optional
        Number of filters, also the channel dimension.
    kernel_size : int or Sequence[int], default 1
        Kernel size (filter size) of the layer,
        should be compatible with `input_shape`.
    stride : int or Sequence[int], default 1
        Stride (down-sampling length) of the layer,
        should be compatible with `input_shape`.
    padding : int or Sequence[int], default 0
        Padding length(s) of the layer,
        should be compatible with `input_shape`.
    output_padding : int or Sequence[int], default 0
        Additional size added to one side of the output shape,
        used only for transpose convolution.
    dilation : int or Sequence[int], default 1
        Dilation of the layer, should be compatible with `input_shape`.
    channel_last : bool, default False
        Whether the channel dimension is the last dimension,
        or the second dimension (the first is the batch dimension by convention).
    asymmetric_padding : Sequence[int] or Sequence[Sequence[int]], optional
        (2-)sequence of int or sequence of (2-)sequence of int
        asymmetric paddings for all dimensions or for each dimension.

    Returns
    -------
    output_shape : tuple
        Shape of the output :class:`~torch.Tensor`.

    References
    ----------
    .. [#disc] https://discuss.pytorch.org/t/utility-function-for-calculating-the-shape-of-a-conv-output/11173/5

    """
    # check validity of arguments
    __TYPES__ = [
        "conv",
        "convolution",
        "deconv",
        "deconvolution",
        "transposeconv",
        "transposeconvolution",
        "maxpool",
        "maxpooling",
        "avgpool",
        "avgpooling",
        "averagepool",
        "averagepooling",
    ]
    lt = "".join(layer_type.lower().split("_"))
    assert lt in __TYPES__, f"Unknown layer type `{layer_type}`, should be one of: {__TYPES__}"

    def assert_positive_integer(num):
        return isinstance(num, int) and num > 0

    def assert_non_negative_integer(num):
        return isinstance(num, int) and num >= 0

    dim = len(input_shape) - 2
    assert dim > 0, (
        "`input_shape` should be a sequence of length at least 3, "
        "to be a valid (with batch and channel) shape of a non-degenerate Tensor"
    )
    assert all(
        [s is None or assert_positive_integer(s) for s in input_shape]
    ), "`input_shape` should be a sequence containing only `None` and positive integers"

    if num_filters is not None:
        assert assert_positive_integer(num_filters), "`num_filters` should be `None` or positive integer"
    assert all(
        [assert_positive_integer(num) for num in np.asarray(kernel_size).flatten().tolist()]
    ), "`kernel_size` should contain only positive integers"
    assert all(
        [assert_positive_integer(num) for num in np.asarray(stride).flatten().tolist()]
    ), "`stride` should contain only positive integers"
    assert all(
        [assert_non_negative_integer(num) for num in np.asarray(padding).flatten().tolist()]
    ), "`padding` should contain only non-negative integers"
    assert all(
        [assert_non_negative_integer(num) for num in np.asarray(output_padding).flatten().tolist()]
    ), "`output_padding` should contain only non-negative integers"
    assert all(
        [assert_positive_integer(num) for num in np.asarray(dilation).flatten().tolist()]
    ), "`dilation` should contain only positive integers"

    if lt in [
        "conv",
        "convolution",
    ]:
        # as function of dilation, kernel_size
        def minus_term(d, k):
            return d * (k - 1) + 1

        out_channels = num_filters
    elif lt in [
        "maxpool",
        "maxpooling",
    ]:

        def minus_term(d, k):
            return d * (k - 1) + 1

        out_channels = input_shape[-1] if channel_last else input_shape[1]
    elif lt in [
        "avgpool",
        "avgpooling",
        "averagepool",
        "averagepooling",
    ]:

        def minus_term(d, k):
            return k

        out_channels = input_shape[-1] if channel_last else input_shape[1]
    elif lt in [
        "deconv",
        "deconvolution",
        "transposeconv",
        "transposeconvolution",
    ]:
        out_channels = num_filters

    def check_output_validity(shape):
        assert all(p is None or p > 0 for p in shape), f"output shape `{shape}` is illegal, please check input arguments"
        return shape

    # none_dim_msg = "only batch and channel dimension can be `None`"
    # if channel_last:
    #     assert all([n is not None for n in input_shape[1:-1]]), none_dim_msg
    # else:
    #     assert all([n is not None for n in input_shape[2:]]), none_dim_msg
    none_dim_msg = "spatial dimensions should be all `None`, or all not `None`"
    if channel_last:
        if all([n is None for n in input_shape[1:-1]]):
            if out_channels is None:  # type: ignore
                raise ValueError("out channel dimension and spatial dimensions are all `None`")
            output_shape = tuple(list(input_shape[:-1]) + [out_channels])  # type: ignore
            return check_output_validity(output_shape)
        elif any([n is None for n in input_shape[1:-1]]):
            raise ValueError(none_dim_msg)
    else:
        if all([n is None for n in input_shape[2:]]):
            if out_channels is None:  # type: ignore
                raise ValueError("out channel dimension and spatial dimensions are all `None`")
            output_shape = tuple([input_shape[0], out_channels] + list(input_shape[2:]))  # type: ignore
            return check_output_validity(output_shape)
        elif any([n is None for n in input_shape[2:]]):
            raise ValueError(none_dim_msg)

    if isinstance(kernel_size, int):
        _kernel_size = list(repeat(kernel_size, dim))
    elif len(kernel_size) == dim:
        _kernel_size = kernel_size
    else:
        raise ValueError(
            f"input has {dim} dimensions, while kernel has {len(kernel_size)} dimensions, "
            "both not including the channel dimension"
        )

    if isinstance(stride, int):
        _stride = list(repeat(stride, dim))
    elif len(stride) == dim:
        _stride = stride
    else:
        raise ValueError(
            f"input has {dim} dimensions, while `kernel` has {len(stride)} dimensions, "
            "both not including the channel dimension"
        )

    # NOTE: asymmetric padding along one spatial dimension
    # seems not supported yet by PyTorch's builtin Module classes
    if isinstance(padding, int):
        _padding = list(repeat(list(repeat(padding, 2)), dim))
    # elif len(padding) == 2 and isinstance(padding[0], int):
    #     _padding = list(repeat(padding, dim))
    # elif (
    #     len(padding) == dim
    #     and all([isinstance(p, Sequence) for p in padding])
    #     and all([len(p) == 2 for p in padding])
    # ):
    elif len(padding) == dim:
        _padding = [list(repeat(p, 2)) for p in padding]
    else:
        raise ValueError(
            f"input has {dim} dimensions, while `padding` has {len(padding)} dimensions, "
            "both not including the channel dimension"
        )
        # raise ValueError("Invalid `padding`")

    if asymmetric_padding is not None:
        assert hasattr(asymmetric_padding, "__len__"), "Invalid `asymmetric_padding`"
        if isinstance(asymmetric_padding[0], int):
            assert len(asymmetric_padding) == 2 and isinstance(asymmetric_padding[1], int), "Invalid `asymmetric_padding`"
            _asymmetric_padding = list(repeat(asymmetric_padding, dim))
        else:
            assert len(asymmetric_padding) == dim and all(
                len(ap) == 2 and all(isinstance(p, int) for p in ap) for ap in asymmetric_padding  # type: ignore
            ), "Invalid `asymmetric_padding`"
            _asymmetric_padding = asymmetric_padding
        for idx in range(dim):
            _padding[idx][0] += _asymmetric_padding[idx][0]  # type: ignore
            _padding[idx][1] += _asymmetric_padding[idx][1]  # type: ignore

    if isinstance(output_padding, int):
        _output_padding = list(repeat(output_padding, dim))
    elif len(output_padding) == dim:
        _output_padding = output_padding
    else:
        raise ValueError(
            f"input has {dim} dimensions, while `output_padding` has {len(output_padding)} dimensions, "
            "both not including the channel dimension"
        )

    if isinstance(dilation, int):
        _dilation = list(repeat(dilation, dim))
    elif len(dilation) == dim:
        _dilation = dilation
    else:
        raise ValueError(
            f"input has {dim} dimensions, while `dilation` has {len(dilation)} dimensions, "
            "both not including the channel dimension"
        )

    if channel_last:
        _input_shape = list(input_shape[1:-1])
    else:
        _input_shape = list(input_shape[2:])

    if lt in [
        "deconv",
        "deconvolution",
        "transposeconv",
        "transposeconvolution",
    ]:
        output_shape = [
            (i - 1) * s - sum(p) + d * (k - 1) + o + 1
            for i, p, o, d, k, s in zip(
                _input_shape,
                _padding,
                _output_padding,
                _dilation,
                _kernel_size,
                _stride,
            )
        ]
    else:
        output_shape = [
            floor(((i + sum(p) - minus_term(d, k)) / s) + 1)  # type: ignore
            for i, p, d, k, s in zip(_input_shape, _padding, _dilation, _kernel_size, _stride)
        ]
    if channel_last:
        output_shape = tuple([input_shape[0]] + output_shape + [out_channels])  # type: ignore
    else:
        output_shape = tuple([input_shape[0], out_channels] + output_shape)  # type: ignore

    return check_output_validity(output_shape)


def compute_conv_output_shape(
    input_shape: Sequence[Union[int, None]],
    num_filters: Optional[int] = None,
    kernel_size: Union[Sequence[int], int] = 1,
    stride: Union[Sequence[int], int] = 1,
    padding: Union[Sequence[int], int] = 0,
    dilation: Union[Sequence[int], int] = 1,
    channel_last: bool = False,
    asymmetric_padding: Optional[Union[Sequence[int], Sequence[Sequence[int]]]] = None,
) -> Tuple[Union[int, None], ...]:
    """Compute the output shape of a convolution layer.

    Parameters
    ----------
    input_shape : Sequence[Union[int, None]]
        Shape of an input :class:`~torch.Tensor`.
        The first dimension is the batch dimension,
        which is allowed to be `None`.
    num_filters : int, optional
        Number of filters, also the channel dimension.
    kernel_size : int or Sequence[int], default 1
        Kernel size (filter size) of the layer,
        should be compatible with `input_shape`.
    stride : int or Sequence[int], default 1
        Stride (down-sampling length) of the layer,
        should be compatible with `input_shape`.
    padding : int or Sequence[int], default 0
        Padding length(s) of the layer,
        should be compatible with `input_shape`.
    dilation : int or Sequence[int], default 1
        Dilation of the layer, should be compatible with `input_shape`.
    channel_last : bool, default False
        Whether the channel dimension is the last dimension,
        or the second dimension (the first is the batch dimension by convention).
    asymmetric_padding : Sequence[int] or Sequence[Sequence[int]], optional
        (2-)sequence of int or sequence of (2-)sequence of int
        asymmetric paddings for all dimensions or for each dimension.

    Returns
    -------
    output_shape : tuple
        Shape of the output :class:`~torch.Tensor`.

    """
    output_shape = compute_output_shape(
        "conv",
        input_shape,
        num_filters,
        kernel_size,
        stride,
        padding,
        0,
        dilation,
        channel_last,
        asymmetric_padding,
    )
    return output_shape


def compute_maxpool_output_shape(
    input_shape: Sequence[Union[int, None]],
    kernel_size: Union[Sequence[int], int] = 1,
    stride: Union[Sequence[int], int] = 1,
    padding: Union[Sequence[int], int] = 0,
    dilation: Union[Sequence[int], int] = 1,
    channel_last: bool = False,
) -> Tuple[Union[int, None], ...]:
    """Compute the output shape of a maxpool layer.

    Parameters
    ----------
    input_shape : Sequence[Union[int, None]]
        Shape of an input :class:`~torch.Tensor`.
        The first dimension is the batch dimension,
        which is allowed to be `None`.
    kernel_size : int or Sequence[int], default 1
        Kernel size (filter size) of the layer,
        should be compatible with `input_shape`.
    stride : int or Sequence[int], default 1
        Stride (down-sampling length) of the layer,
        should be compatible with `input_shape`.
    padding : int or Sequence[int], default 0
        Padding length(s) of the layer,
        should be compatible with `input_shape`.
    dilation : int or Sequence[int], default 1
        Dilation of the layer, should be compatible with `input_shape`.
    channel_last : bool, default False
        Whether the channel dimension is the last dimension,
        or the second dimension (the first is the batch dimension by convention).

    Returns
    -------
    output_shape : tuple
        Shape of the output :class:`~torch.Tensor`.

    """
    output_shape = compute_output_shape(
        "maxpool",
        input_shape,
        1,
        kernel_size,
        stride,
        padding,
        0,
        dilation,
        channel_last,
    )
    return output_shape


def compute_avgpool_output_shape(
    input_shape: Sequence[Union[int, None]],
    kernel_size: Union[Sequence[int], int] = 1,
    stride: Union[Sequence[int], int] = 1,
    padding: Union[Sequence[int], int] = 0,
    channel_last: bool = False,
) -> Tuple[Union[int, None], ...]:
    """Compute the output shape of a avgpool layer.

    Parameters
    ----------
    input_shape : Sequence[Union[int, None]]
        Shape of an input :class:`~torch.Tensor`.
        The first dimension is the batch dimension,
        which is allowed to be `None`.
    kernel_size : int or Sequence[int], default 1
        Kernel size (filter size) of the layer,
        should be compatible with `input_shape`.
    stride : int or Sequence[int], default 1
        Stride (down-sampling length) of the layer,
        should be compatible with `input_shape`.
    padding : int or Sequence[int], default 0
        Padding length(s) of the layer,
        should be compatible with `input_shape`.
    channel_last : bool, default False
        Whether the channel dimension is the last dimension,
        or the second dimension (the first is the batch dimension by convention).

    Returns
    -------
    output_shape : tuple
        Shape of the output :class:`~torch.Tensor`.

    """
    output_shape = compute_output_shape(
        "avgpool",
        input_shape,
        1,
        kernel_size,
        stride,
        padding,
        0,
        1,
        channel_last,
    )
    return output_shape


def compute_deconv_output_shape(
    input_shape: Sequence[Union[int, None]],
    num_filters: Optional[int] = None,
    kernel_size: Union[Sequence[int], int] = 1,
    stride: Union[Sequence[int], int] = 1,
    padding: Union[Sequence[int], int] = 0,
    output_padding: Union[Sequence[int], int] = 0,
    dilation: Union[Sequence[int], int] = 1,
    channel_last: bool = False,
    asymmetric_padding: Optional[Union[Sequence[int], Sequence[Sequence[int]]]] = None,
) -> Tuple[Union[int, None], ...]:
    """Compute the output shape of a transpose convolution layer

    Parameters
    ----------
    input_shape : Sequence[Union[int, None]]
        Shape of an input :class:`~torch.Tensor`.
        The first dimension is the batch dimension,
        which is allowed to be `None`.
    num_filters : int, optional
        Number of filters, also the channel dimension.
    kernel_size : int or Sequence[int], default 1
        Kernel size (filter size) of the layer,
        should be compatible with `input_shape`.
    stride : int or Sequence[int], default 1
        Stride (down-sampling length) of the layer,
        should be compatible with `input_shape`.
    padding : int or Sequence[int], default 0
        Padding length(s) of the layer,
        should be compatible with `input_shape`.
    output_padding : int or Sequence[int], default 0
        Additional size added to one side of the output shape.
    dilation : int or Sequence[int], default 1
        Dilation of the layer, should be compatible with `input_shape`.
    channel_last : bool, default False
        Whether the channel dimension is the last dimension,
        or the second dimension (the first is the batch dimension by convention).
    asymmetric_padding : Sequence[int] or Sequence[Sequence[int]], optional
        (2-)sequence of int or sequence of (2-)sequence of int
        asymmetric paddings for all dimensions or for each dimension.

    Returns
    -------
    output_shape : tuple
        Shape of the output :class:`~torch.Tensor`.

    """
    output_shape = compute_output_shape(
        "deconv",
        input_shape,
        num_filters,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        channel_last,
        asymmetric_padding,
    )
    return output_shape


compute_sequential_output_shape_docstring = """

    Parameters
    ----------
    seq_len : int, optional
        Length of the input tensors.
    batch_size : int, optional
        Batch size of the input tensors.

    Returns
    -------
    output_shape : sequence
        The output shape of the module.

    """


@add_docstring(compute_sequential_output_shape_docstring, mode="append")
def compute_sequential_output_shape(
    model: nn.Sequential,
    seq_len: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> Sequence[Union[int, None]]:
    """Compute the output shape of a sequential model."""
    assert issubclass(type(model), nn.Sequential), f"model should be nn.Sequential, but got {type(model)}"
    _seq_len = seq_len
    if len(model) == 0:
        raise AssertionError("model has no modules")
    for module in model:
        output_shape = module.compute_output_shape(_seq_len, batch_size)
        _, _, _seq_len = output_shape
    return output_shape  # type: ignore


def compute_module_size(
    module: nn.Module,
    requires_grad: bool = True,
    include_buffers: bool = False,
    human: bool = False,
) -> Union[int, str]:
    """compute the size (number of parameters)
    of a :class:`~torch.nn.Module`.

    Parameters
    ----------
    module : torch.nn.Module
        The :class:`~torch.nn.Module` to compute the size.
    requires_grad : bool, default True
        Whether to only count the parameters that require gradients.

        .. versionadded:: 0.0.26
    include_buffers : bool, default False
        Whether to include the buffers.
        If `requires_grad` is True, then `include_buffers` is ignored.

        .. versionadded:: 0.0.26
    human : bool, default False
        Size is returned in a way that is easy to read by a human,
        by appending a suffix corresponding to the unit (B, K, M, G, T, P).

    Returns
    -------
    n_params : int or str
        Size (number of parameters) of this :class:`~torch.nn.Module`,
        or a string representing the memory size.

    Examples
    --------
    >>> import torch
    >>> class Model(torch.nn.Sequential):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.add_module("linear", torch.nn.Linear(10, 20, dtype=torch.float16))
    ...         self.register_buffer("hehe", torch.ones(20, 2, dtype=torch.float64))
    >>> model = Model()
    >>> model.linear.weight.requires_grad_(False)
    >>> compute_module_size(model)
    20
    >>> compute_module_size(model, requires_grad=False)
    220
    >>> compute_module_size(model, requires_grad=False, include_buffers=True)
    260
    >>> compute_module_size(model, requires_grad=False, include_buffers=True, human=True)
    '0.7K'
    >>> compute_module_size(model, requires_grad=False, include_buffers=False, human=True)
    '0.4K'
    >>> compute_module_size(model, human=True)
    '40.0B'

    """
    if requires_grad:
        tensor_containers = filter(lambda p: p.requires_grad, module.parameters())
        if include_buffers:
            warnings.warn(
                "`include_buffers` is ignored when `requires_grad` is True",
                RuntimeWarning,
            )
    elif include_buffers:
        tensor_containers = chain(module.parameters(), module.buffers())
    else:
        tensor_containers = module.parameters()
    if human:
        size_dict = {
            "torch.float16": 2,
            "torch.float32": 4,
            "torch.float64": 8,
            "torch.int8": 1,
            "torch.int16": 2,
            "torch.int32": 4,
            "torch.int64": 8,
            "torch.uint8": 1,
        }
        # n_params = sum([np.prod(item.size()) * size_dict[str(item.dtype)] for item in tensor_containers])
        n_params = sum([item.numel() * size_dict[str(item.dtype)] for item in tensor_containers])
        div_count = 0
        while n_params >= 1024 * 0.1:
            n_params /= 1024
            div_count += 1
        cvt_dict = {c: u for c, u in enumerate(list("BKMGTP"))}
        n_params = f"""{n_params:.1f}{cvt_dict[div_count]}"""
    else:
        # n_params = int(sum([np.prod(item.size()) for item in tensor_containers]))
        n_params = sum([item.numel() for item in tensor_containers])
    return n_params


def compute_receptive_field(
    kernel_sizes: Union[Sequence[int], int] = 1,
    strides: Union[Sequence[int], int] = 1,
    dilations: Union[Sequence[int], int] = 1,
    input_len: Optional[int] = None,
    fs: Optional[Union[int, float]] = None,
) -> Union[int, float]:
    """Compute the receptive field of several types of
    :class:`~torch.nn.Module`.

    Computes the (generic) receptive field of feature map of certain channel,
    from certain flow (if not merged, different flows, e.g.
    shortcut, must be computed separately),
    for convolutions, (non-global) poolings.
    "generic" refers to a general position, rather than specific positions,
    like on the edges, whose receptive field is definitely different.

    In CNNs, for any element of some layer, its receptive field refers to
    all the elements (from all the previous layers) that may affect the calculation of
    during the forward propagation [:footcite:ct:`zhang2023dive`].
    (See `this url <https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html#feature-maps-and-receptive-fields>`_)

    The receptive field is computed as follows.
    Let the layers has kernel size, stride, dilation :math:`(k_n, s_n, d_n)` respectively.
    Let each feature map has receptive field length :math:`r_n`,
    and the difference of receptive fields of adjacent positions (layers) be :math:`f_n`.
    By convention, :math:`(r_0, f_0) = (1, 1)`. Then one has

    .. math::

        \\begin{eqnarray}
        r_{n+1} & = & r_n + d_n(k_n-1)f_n, \\\\
        f_{n+1} & = & s_n f_n.
        \\end{eqnarray}

    Hence

    .. math::

        \\begin{eqnarray}
        f_{n} & = & \\prod\\limits_{i=0}^{n-1} s_i, \\\\
        r_{n} & = & 1 + \\sum\\limits_{i=0}^{n-1} d_i(k_i-1) \\prod\\limits_{i=0}^{j-1} s_j,
        \\end{eqnarray}

    with empty products equaling 1 by convention.

    Parameters
    ----------
    kernel_sizes : int or Sequence[int], default 1
        The sequence of kernel size for all the layers in the flow.
    strides : int or Sequence[int], default 1
        The sequence of strides for all the layers in the flow
    dilations : int or Sequence[int], default 1
        The sequence of strides for all the layers in the flow
    input_len : int, optional
        Length of the first feature map in the flow.
    fs : int, optional
        Sampling frequency of the input signal.
        If is not ``None``, then the receptive field is returned in seconds.

        .. versionadded:: 0.0.28

    Returns
    -------
    receptive_field : int or float
        (Length of) the receptive field, in samples if `fs` is ``None``,
        otherwise in seconds.

    Examples
    --------
    >>> compute_receptive_field([11,2,7,7,2,5,5,5,2],[1,2,1,1,2,1,1,1,2])
    90
    >>> compute_receptive_field([11,2,7,7,2,5,5,5,2],[1,2,1,1,2,1,1,1,2],fs=500)
    0.18
    >>> compute_receptive_field([11,2,7,7,2,5,5,5,2],[1,2,1,1,2,1,1,1,2],[2,1,2,4,1,8,8,8,1])
    484
    >>> compute_receptive_field([11,2,7,7,2,5,5,5,2],[1,2,1,1,2,1,1,1,2],[4,1,4,8,1,16,32,64,1])
    1984

    The above example exhibits the receptive fields of the output feature maps
    of the 3 branches of the multi-scopic net, using its original hyper-parameters,
    (note the 3 max pooling layers).


    .. footbibliography::

    """
    _kernel_sizes = [kernel_sizes] if isinstance(kernel_sizes, int) else list(kernel_sizes)
    num_layers = len(_kernel_sizes)
    _strides = list(repeat(strides, num_layers)) if isinstance(strides, int) else list(strides)
    _dilations = list(repeat(dilations, num_layers)) if isinstance(dilations, int) else list(dilations)
    assert num_layers == len(_strides) == len(_dilations)
    receptive_field = 1
    for idx, (k, d) in enumerate(zip(_kernel_sizes, _dilations)):
        s = np.prod(_strides[:idx]) if idx > 0 else 1
        receptive_field += d * (k - 1) * s
    if input_len is not None:
        receptive_field = min(receptive_field, input_len)
    if fs is not None:
        receptive_field /= fs
    return make_serializable(receptive_field)  # type: ignore


def default_collate_fn(
    batch: Sequence[Union[Tuple[NDArray, ...], Dict[str, NDArray]]],
) -> Union[Tuple[Tensor, ...], Dict[str, Tensor]]:
    """Default collate functions for model training.

    The data generator (:class:`~torch.utils.data.Dataset`) should
    generate (`__getitem__`) n-tuples ``signals, labels, ...``,
    or dictionaries of tensors.

    Parameters
    ----------
    batch : sequence
        Sequence of n-tuples,
        in which the first element is the signal, the second is the label, ...;
        or sequence of dictionaries of tensors.

    Returns
    -------
    tuple or dict
        Tuple or dict of :class:`~torch.Tensor`, which are
        the concatenated values to feed into neural networks.

    """
    if isinstance(batch[0], dict):
        keys = batch[0].keys()
        collated = _default_collate_fn([tuple(b[k] for k in keys) for b in batch])  # type: ignore
        return {k: collated[i] for i, k in enumerate(keys)}
    else:
        return _default_collate_fn(batch)  # type: ignore


def _default_collate_fn(batch: Sequence[Tuple[NDArray, ...]]) -> Tuple[Tensor, ...]:
    """Collate functions for tuples of tensors.

    The data generator (:class:`~torch.utils.data.Dataset`) should
    generate (`__getitem__`) n-tuples ``signals, labels, ...``,
    or dictionaries of tensors.

    Parameters
    ----------
    batch : sequence
        Sequence of n-tuples,
        in which the first element is the signal, the second is the label, ...

    Returns
    -------
    Tuple[torch.Tensor]
        The concatenated values to feed into neural networks.

    """
    try:
        n_fields = len(batch[0])
    except Exception:
        raise ValueError("Invalid batch")
    if n_fields == 0:
        raise ValueError("No data")
    ret = []
    for i in range(n_fields):
        values = [[item[i]] for item in batch]
        values = np.concatenate(values, axis=0)
        values = torch.from_numpy(values)
        ret.append(values)
    return tuple(ret)


def _adjust_cnn_filter_lengths(
    config: dict,
    fs: int,
    ensure_odd: bool = True,
    pattern: str = "filter_length|filter_size",
) -> dict:
    """
    Adjust the filter lengths (kernel sizes) in the config for
    convolutional neural networks, according to the new sampling frequency.

    Parameters
    ----------
    config : dict
        The config dictionary. This `dict` is **NOT** modified.
    fs : int
        The new sampling frequency.
    ensure_odd : bool, default True
        If True, the new filter lengths are ensured to be odd.
    pattern : str, default "filter_length|filter_size"
        The pattern to search for in the config items related to filter lengths.

    Returns
    -------
    config : dict
        The adjusted config dictionary.

    """
    assert "fs" in config
    config = deepcopy(config)
    for k, v in config.items():
        if isinstance(v, dict):
            tmp_config = deepcopy(v)
            original_fs = tmp_config.get("fs", None)
            tmp_config.update({"fs": config["fs"]})
            config[k] = _adjust_cnn_filter_lengths(tmp_config, fs, ensure_odd, pattern)
            if original_fs is None:
                config[k].pop("fs", None)
            else:
                config[k]["fs"] = fs
        elif re.findall(pattern, k):
            if isinstance(v, (Sequence, np.ndarray)):  # DO NOT use `Iterable`
                config[k] = [
                    _adjust_cnn_filter_lengths({"filter_length": fl, "fs": config["fs"]}, fs, ensure_odd)["filter_length"]
                    for fl in v
                ]
            elif isinstance(v, (int, float)):
                # DO NOT use `int`, which might not work for numpy array elements
                if v > 1:  # type: ignore
                    config[k] = int(round(v * fs / config["fs"]))
                    if ensure_odd:
                        config[k] = config[k] - config[k] % 2 + 1
        elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            tmp_configs = [_adjust_cnn_filter_lengths({k: item, "fs": config["fs"]}, fs, ensure_odd, pattern) for item in v]
            config[k] = [item[k] for item in tmp_configs]
    return config


def adjust_cnn_filter_lengths(
    config: dict,
    fs: int,
    ensure_odd: bool = True,
    pattern: str = "filter_length|filter_size",
) -> dict:
    """
    Adjust the filter lengths in the config for
    convolutional neural networks, according to the new sampling frequency.

    Parameters
    ----------
    config : dict
        The config dictionary. This `dict` is **NOT** modified.
    fs : int
        The new sampling frequency.
    ensure_odd : bool, default True
        If True, the new filter lengths are ensured to be odd.
    pattern : str, default "filter_length|filter_size"
        The pattern to search for in the config items related to filter lengths.

    Returns
    -------
    config : dict
        The adjusted config dictionary.

    """
    config = _adjust_cnn_filter_lengths(config, fs, ensure_odd, pattern)
    config["fs"] = fs
    return config


class SizeMixin(object):
    """Mixin class for size related properties and methods.

    Provides :attr:`module_size` (number of trainable parameters),
    :attr:`sizeof` (memory footprint in bytes, incl. buffers), their
    human-readable ``_``-suffixed string variants, and :attr:`dtype` /
    :attr:`device` of the module's parameters.
    """

    @property
    def module_size(self) -> int:
        """Size of trainable parameters in the model in terms of number of parameters."""
        return compute_module_size(self)  # type: ignore

    @property
    def module_size_(self) -> str:
        """Size of trainable parameters in the model in terms of memory capacity."""
        return compute_module_size(self, human=True)  # type: ignore

    @property
    def sizeof(self) -> int:
        """Size of the model in terms of number of parameters, including non-trainable parameters and buffers."""
        return compute_module_size(self, requires_grad=False, include_buffers=True, human=False)  # type: ignore

    @property
    def sizeof_(self) -> str:
        """Size of the model in terms of memory capacity, including non-trainable parameters and buffers."""
        return compute_module_size(self, requires_grad=False, include_buffers=True, human=True)  # type: ignore

    @property
    def dtype(self) -> torch.dtype:
        try:
            return next(self.parameters()).dtype  # type: ignore
        except StopIteration:
            return torch.float32
        except Exception as err:
            raise err  # unknown error

    @property
    def device(self) -> torch.device:
        try:
            return next(self.parameters()).device  # type: ignore
        except StopIteration:
            return torch.device("cpu")
        except Exception as err:
            raise err  # unknown error

    @property
    def dtype_(self) -> str:
        return str(self.dtype).replace("torch.", "")

    @property
    def device_(self) -> str:
        return str(self.device)

    def compute_features_output_shape(self, *args: Any, **kwargs: Any) -> Sequence[Union[int, None]]:
        """Compute the output shape of the features.

        By default, this is the same as the output shape of the model.
        For backbones with pooling and classification heads, this should be
        overridden to return the shape of the features before global pooling.

        Parameters
        ----------
        *args : Any
            Positional arguments passed to `compute_output_shape`.
        **kwargs : Any
            Keyword arguments passed to `compute_output_shape`.

        Returns
        -------
        output_shape : sequence
            Output shape of the features.

        """
        return self.compute_output_shape(*args, **kwargs)


def make_safe_globals(obj: Any, remove_paths: bool = True) -> Any:
    """Make a dictionary or a dictionary-like object safe for serialization.

    Parameters
    ----------
    obj : Any
        The dictionary or dictionary-like object.
    remove_paths : bool, default True
        Whether to remove paths in the dictionary.

    Returns
    -------
    Any
        The safe dictionary, which will be a plain `dict` for `CFG` or `dict` objects.

    Notes
    -----
    Fields that cannot be represented in a saved config (non-builtin,
    non-torch types; and, with ``remove_paths=True``, values that look like
    filesystem paths, including strings that happen to exist on disk) are
    dropped.  A silently missing config key (e.g. ``db_dir``) is hard to
    diagnose from a loaded checkpoint, so a :class:`RuntimeWarning` lists
    the dropped fields.

    """
    dropped: List[str] = []
    sg = _make_safe_globals(obj, remove_paths, "", dropped)
    if dropped:
        warnings.warn(
            "`make_safe_globals` dropped the following fields from the config "
            "(non-serializable or path-like values); they will be missing from the "
            f"saved config: {'; '.join(sorted(dropped))}",
            RuntimeWarning,
        )
    return sg  # type: ignore


def _make_safe_globals(obj: Any, remove_paths: bool, path: str, dropped: List[str]) -> Any:
    """Recursive worker of :func:`make_safe_globals`, recording dropped fields into `dropped`."""
    if isinstance(obj, (CFG, dict)):
        sg = {k: _make_safe_globals(v, remove_paths, f"{path}.{k}" if path else str(k), dropped) for k, v in obj.items()}
        sg = {k: v for k, v in sg.items() if v is not None}
    elif isinstance(obj, (list, tuple)):
        sg = [_make_safe_globals(item, remove_paths, f"{path}[{idx}]", dropped) for idx, item in enumerate(obj)]
        sg = [item for item in sg if item is not None]
        if isinstance(obj, tuple):
            sg = tuple(sg)
    elif isinstance(obj, set):
        sg = {_make_safe_globals(item, remove_paths, f"{path}{{{item!r}}}", dropped) for item in obj}
        sg = {item for item in sg if item is not None}
    elif isinstance(obj, frozenset):
        sg = frozenset({_make_safe_globals(item, remove_paths, f"{path}{{{item!r}}}", dropped) for item in obj})
        sg = frozenset({item for item in sg if item is not None})
    elif isinstance(obj, tuple(item for item in _safe_globals if isinstance(item, type))):
        sg = obj
    elif type(obj).__module__ == "torch" or type(obj).__module__.startswith("torch."):
        sg = obj
    elif is_stdtypes(obj):
        sg = obj
    else:
        dropped.append(f"{path or '<root>'} (type {type(obj).__name__})")
        sg = None
    if remove_paths:
        if isinstance(sg, os.PathLike):
            dropped.append(f"{path or '<root>'} (path-like)")
            sg = None
        elif isinstance(sg, (str, bytes)) and os.path.exists(sg):
            dropped.append(f"{path or '<root>'} (existing path: {sg})")
            sg = None
    return sg  # type: ignore


_SFT_META_MODEL_CFG = "model_config"
_SFT_META_TRAIN_CFG = "train_config"
_SFT_META_FORMAT = "__format__"
_SFT_META_VERSION = "torch_ecg.ckpt.v1"
_SFT_META_EXTRA_JSON_PREFIX = "__extra_json__/"  # JSON-serialized extras
_SFT_EXTRA_TENSOR_PREFIX = "__extra__/"  # Tensor extras grouped under this prefix
_SFT_META_EXTRA_TENSOR_GROUPS = "__extra_tensor_groups__"  # JSON list of groups


def _rebuild_from_stored_configs(
    cls: type,
    model_config: dict,
    train_config: Any,
    path: Path,
) -> Tuple[nn.Module, CFG]:
    """Rebuild a model of `cls` from the configs stored next to its weights, as :meth:`CkptMixin.from_checkpoint` does.

    Parameters
    ----------
    cls : type
        The class of the model, which rebuilds the model from
        ``cls(config=model_config, classes=..., n_leads=...)``.
    model_config : dict
        The full model config stored with the weights.
    train_config : Any
        The train config stored with the weights, from which `classes` and
        `n_leads` are read when it has them.
    path : pathlib.Path
        The checkpoint the configs were read from, for the messages.

    Returns
    -------
    model : torch.nn.Module
        The model, with the class of the checkpoint and without weights.
    aux_config : CFG
        The train config.

    Raises
    ------
    ValueError
        If `train_config` is not a dict: a checkpoint saved without a train
        config may not say of which classes and how many leads the model is.
    RuntimeError
        If the constructor of the model fails, e.g. because the config names
        a block that is not registered at the time of the loading.

    """
    if not isinstance(train_config, dict):
        raise ValueError(
            f"The checkpoint {path.name} stores no train config, so the model cannot be rebuilt from it: "
            "the model was saved with a `train_config` that is not a dict. "
            "Save it again with its train config, or load its weights into a model built by hand."
        )
    aux_config = CFG(train_config)
    kwargs = dict(config=CFG(model_config))
    if "classes" in aux_config:
        kwargs["classes"] = aux_config["classes"]
    if "n_leads" in aux_config:
        kwargs["n_leads"] = aux_config["n_leads"]
    try:
        model = cls(**kwargs)
    except Exception as e:
        # an error of the model, not of the file: reported as what it is
        raise RuntimeError(
            f"Failed to rebuild the model from the model config stored in the checkpoint {path.name}: {type(e).__name__}: {e}"
        ) from e
    return model, aux_config  # type: ignore


class CkptMixin(object):
    """Mixin class for loading from checkpoint class methods"""

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, bytes, os.PathLike],
        device: Optional[torch.device] = None,
        weights_only: Literal[True, False, "auto"] = "auto",
    ) -> Tuple[nn.Module, dict]:
        """Load a model from a checkpoint.

        Parameters
        ----------
        path : `path-like`
            Path to the checkpoint.
            If it is a directory, then this directory should be one of the following cases:
            - contain a `model.safetensors` file, a `model_config.json` file, and a `train_config.json` file.
            - contain only one checkpoint file (with the extension `.pth`, `.pt`, `.safetensors`).
        device : torch.device, optional
            Map location of the model parameters,
            defaults to "cuda" if available, otherwise "cpu".
        weights_only : {"auto", True, False}, default "auto"
            Whether to load only the weights of the model.

            .. versionadded:: 0.0.31

        Returns
        -------
        model : torch.nn.Module
            The model loaded from a checkpoint.
        aux_config : dict
            Auxiliary configs that are needed for data preprocessing, etc.

        """
        _device = device or DEFAULTS.device  # type: ignore
        if weights_only == "auto":
            if hasattr(torch.serialization, "add_safe_globals"):
                weights_only = True
            else:
                weights_only = False

        if isinstance(path, bytes):
            path = path.decode()
        path = Path(path).expanduser().resolve()  # type: ignore

        if path.is_dir():
            candidates = list(path.glob("*.pth")) + list(path.glob("*.pt"))
            assert len(candidates) in [0, 1], "The directory should contain only one checkpoint file"
            if len(candidates) == 0:
                # the directory should contain a `model.safetensors` file, a `model_config.json` file,
                # and a `train_config.json` file
                model_path = path / "model.safetensors"
                train_config_path = path / "train_config.json"
                model_config_path = path / "model_config.json"
                assert model_path.exists(), "model.safetensors file not found"
                assert train_config_path.exists(), "train_config.json file not found"
                assert model_config_path.exists(), "model_config.json file not found"
                train_config = json.loads(train_config_path.read_text())
                model_config = json.loads(model_config_path.read_text())
                model, aux_config = _rebuild_from_stored_configs(cls, model_config, train_config, path)
                model.load_state_dict(load_file(model_path, device="cpu"))  # type: ignore
                model.to(_device)  # type: ignore
                return model, aux_config  # type: ignore

            # we have only one checkpoint file in the directory
            # and we will use `torch.load` to load the model
            path = candidates[0]

        if path.suffix == ".safetensors":  # load safetensors format file
            try:
                with safe_open(str(path), framework="pt", device="cpu") as f:  # type: ignore
                    meta = f.metadata() or {}
                    state_dict = None
                    if _SFT_META_MODEL_CFG in meta and _SFT_META_TRAIN_CFG in meta:
                        model_config = json.loads(meta[_SFT_META_MODEL_CFG])
                        train_config = json.loads(meta[_SFT_META_TRAIN_CFG])
                        # load only model weights, and ignores extra tensors
                        state_dict = {
                            key: f.get_tensor(key) for key in f.keys() if not key.startswith(_SFT_EXTRA_TENSOR_PREFIX)
                        }
            except Exception as e:
                # failed to read the file, or its metadata
                raise RuntimeError(
                    "Failed to load the safetensors file. "
                    "The file may be corrupted, or the version of safetensors is incompatible. "
                    "Try updating safetensors to the latest version, or check the file integrity."
                ) from e
            if state_dict is not None:
                # the model is rebuilt outside the block above: an error of the model
                # is not a failure to read the file, and is reported as what it is
                model, aux_config = _rebuild_from_stored_configs(cls, model_config, train_config, path)
                model.load_state_dict(state_dict, strict=True)  # type: ignore
                model.to(_device)  # type: ignore
                return model, aux_config  # type: ignore

        try:
            ckpt = torch.load(path, map_location=_device, weights_only=weights_only)
        except pickle.UnpicklingError as pue:
            raise RuntimeError(
                "Failed to load the checkpoint. This may be due to the changes in PyTorch 2.6+ "
                "which defaults to `weights_only=True` for security reasons. "
                "The checkpoint may contain custom classes like `CFG` or `DTYPE` that are not "
                "allowed by default. Try updating `torch_ecg` to the latest version, "
                "or setting `weights_only=False` if you trust the source of the checkpoint. "
                "Another possible reason is that you are trying to load a model trained with numpy 1, "
                f"but the current numpy version is {np.__version__}. "
            ) from pue
        aux_config = ckpt.get("train_config", None) or ckpt.get("config", None)
        if aux_config is not None and not isinstance(aux_config, CFG):
            aux_config = CFG(aux_config)
        assert aux_config is not None, "input checkpoint has no sufficient data to recover a model"
        model_config = ckpt["model_config"]
        if not isinstance(model_config, CFG):
            model_config = CFG(model_config)
        kwargs = dict(config=model_config)
        if "classes" in aux_config:
            kwargs["classes"] = aux_config["classes"]
        if "n_leads" in aux_config:
            kwargs["n_leads"] = aux_config["n_leads"]
        model = cls(**kwargs)
        model.load_state_dict(ckpt["model_state_dict"])  # type: ignore
        model.to(_device)  # type: ignore
        return model, aux_config  # type: ignore

    @classmethod
    def from_remote(
        cls,
        url: str,
        model_dir: Union[str, bytes, os.PathLike],
        filename: Optional[str] = None,
        device: Optional[torch.device] = None,
        weights_only: Literal[True, False, "auto"] = "auto",
    ) -> Tuple[nn.Module, dict]:
        """Load the model from the remote model.

        Parameters
        ----------
        url : str
            URL of the remote model.
        model_dir : `path-like`
            Path for downloading the model.
        filename : str, optional
            Filename of the model to save, defaults to the basename of the URL.
        device : torch.device, optional
            Map location of the model parameters,
            defaults to "cuda" if available, otherwise "cpu".
        weights_only : {"auto", True, False}, default "auto"
            Whether to load only the weights of the model.

            .. versionadded:: 0.0.31

        Returns
        -------
        model : torch.nn.Module
            The model loaded from a checkpoint.
        aux_config : dict
            Auxiliary configs that are needed for data preprocessing, etc.

        """
        model_path_or_dir = http_get(url, model_dir, extract="auto", filename=filename)
        return cls.from_checkpoint(model_path_or_dir, device=device, weights_only=weights_only)

    def save(
        self,
        path: Union[str, bytes, os.PathLike],
        train_config: CFG,
        model_config: Optional[CFG] = None,
        extra_items: Optional[dict] = None,
        use_safetensors: Optional[bool] = None,
        safetensors_single_file: bool = True,
        state_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Path:
        """Save the model to disk.

        .. note::

            If `path` has a suffix of `.pth` or `.pt`, `safetensors` will NOT be used unless `use_safetensors=True` is explicitly set.
            Otherwise, `safetensors` is used by default.

        Parameters
        ----------
        path : `path-like`
            Path to save the model.
        train_config : CFG
            Config for training the model,
            used when one restores the model.
        model_config : CFG, optional
            The full (outer) model config to persist, from which the model
            can be reconstructed by :meth:`from_checkpoint` via
            ``cls(config=...)``.  Defaults to ``self.config`` (the model's
            own config), which for models that wrap a backbone is usually
            an inner architecture config missing the top-level
            ``classes`` / ``n_leads`` fields -- pass the full config
            (e.g. the trainer's ``model_config``) whenever available.

            .. versionadded:: 0.0.34
        extra_items : dict, optional
            Extra items to save along with the model.
            The values should be serializable: can be saved as a json file,
            or is a dict of torch tensors.

            .. versionadded:: 0.0.32
        use_safetensors : bool, optional
            Whether to use `safetensors` to save the model.
            If `None`, it is determined by the suffix of `path`:
            if it is `.pth` or `.pt`, then `use_safetensors` is set to False;
            otherwise it is set to True.
            If True, and the suffix of `path` is `.pth` or `.pt`,
            the suffix is changed to `.safetensors`.

            .. versionadded:: 0.0.32
        safetensors_single_file : bool, default True
            Whether to save the metadata along with the state dict into one file.

            .. versionadded:: 0.0.32
        state_dict : dict, optional
            The state dict to save, e.g. a snapshot of the best weights
            taken at an earlier time. If None (default), the current state
            dict of the model (:meth:`state_dict`) is saved.

            .. versionadded:: 0.0.32

        Returns
        -------
        Path
            The actual path the model was saved to (may differ from the input
            ``path`` when the suffix is normalised, e.g. ``.pth`` → ``.safetensors``).

        """
        if isinstance(path, bytes):
            path = path.decode()
        path = Path(path).expanduser().resolve()  # type: ignore
        if not path.parent.exists():
            path.parent.mkdir(parents=True)
        extra_items = extra_items or {}
        sd = self.state_dict() if state_dict is None else state_dict  # type: ignore

        excluded_suffixes = (".pt", ".pth", ".ckpt", ".ckpt.pt", ".ckpt.pth", ".pth.tar", ".pt.tar")
        if use_safetensors is None:
            use_safetensors = path.name.endswith(excluded_suffixes) is False

        _model_config = make_safe_globals(model_config if model_config is not None else self.config)  # type: ignore
        _train_config = make_safe_globals(train_config)

        if path.name.endswith(excluded_suffixes):
            if use_safetensors:
                path = path.with_suffix(".safetensors")
                warnings.warn(
                    f"`safetensors` is used by default. The saved file name is changed to {path.name}", RuntimeWarning
                )
        elif path.suffix == ".safetensors":
            use_safetensors = True

        if use_safetensors and path.suffix != ".safetensors":
            # path has no recognised extension (or a non-standard one such as ".91"
            # from a decimal metric value like "…metric_0.91").  path.with_suffix()
            # would silently truncate the numeric part, so we append instead.
            path = Path(str(path) + ".safetensors")

        if use_safetensors and safetensors_single_file:
            tensors = dict(sd)  # type: ignore

            tensor_groups = []
            for key, val in extra_items.items():
                if isinstance(val, dict) and all(isinstance(v, torch.Tensor) for v in val.values()):
                    tensor_groups.append(key)
                    for tname, ten in val.items():
                        tensors[f"{_SFT_EXTRA_TENSOR_PREFIX}{key}/{tname}"] = ten

            meta = {
                _SFT_META_FORMAT: _SFT_META_VERSION,
                _SFT_META_MODEL_CFG: json.dumps(make_serializable(_model_config), ensure_ascii=False),
                _SFT_META_TRAIN_CFG: json.dumps(make_serializable(_train_config), ensure_ascii=False),
                _SFT_META_EXTRA_TENSOR_GROUPS: json.dumps(sorted(tensor_groups)),
            }
            for key, val in extra_items.items():
                if isinstance(val, dict) and all(isinstance(v, torch.Tensor) for v in val.values()):
                    continue
                meta[f"{_SFT_META_EXTRA_JSON_PREFIX}{key}"] = json.dumps(make_serializable(val), ensure_ascii=False)

            save_file(tensors, path, metadata=meta)
            return path

        if use_safetensors:  # not single file
            # save the model with safetensors with the same name as `path`
            # `model_config` and `train_config` are saved as json files
            path = path.with_suffix("")
            path.mkdir(exist_ok=True)
            _model_config = make_serializable(_model_config)
            _train_config = make_serializable(_train_config)
            (path / "model_config.json").write_text(json.dumps(_model_config, ensure_ascii=False))
            (path / "train_config.json").write_text(json.dumps(_train_config, ensure_ascii=False))
            save_file(sd, path / "model.safetensors")  # type: ignore
            # save extra items
            for key, val in extra_items.items():
                # if val is a dict of torch tensors, save them as safetensors
                if isinstance(val, dict) and all(isinstance(v, torch.Tensor) for v in val.values()):
                    save_file(val, path / f"{key}.safetensors")
                else:
                    (path / f"{key}.json").write_text(json.dumps(make_serializable(val), ensure_ascii=False))
            return path

        torch.save(
            {
                "model_state_dict": sd,  # type: ignore
                "model_config": _model_config,
                "train_config": _train_config,
                **extra_items,
            },
            path,
        )
        return path
