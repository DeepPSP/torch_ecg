"""
Gradient-weighted Class Activation Mapping for the ECG models of this package.

References
----------
https://github.com/jacobgil/pytorch-grad-cam
"""

from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = [
    "GradCam",
]


class GradCam(object):
    """Gradient-weighted Class Activation Mapping for ECG models.

    Called with signals, it returns for each signal the map of one
    class: a :class:`numpy.ndarray` of the length of the signal, with
    values in [0, 1], that shows where the evidence for the class lies
    in the signal. The map of a target
    layer is the activation of each of its channels, weighted by the
    mean over the signal of the gradient of the output of the class
    with respect to the channel, summed over the channels and cut at 0.
    It is scaled to run from 0 to 1 and resampled to the length of the
    signal; with several target layers, the mean of their maps is scaled
    to run from 0 to 1 again. This is the way of the reference
    implementation, but for the resampling: the map is resampled by
    linear interpolation here, with a sample of the map standing for as
    long a stretch of the signal as any other, as the samples of the
    feature maps of a model do; the reference implementation resamples a
    signal with a spline, with its first sample standing for the first
    sample of the map.

    The model is run by its own ``forward``, and the target layers are
    looked at through hooks: the map is the map of the outputs the model
    gives, whatever the model does inside. The gradients are taken of
    the outputs of the class only, and the input is made to require
    them, so that the parameters of the model need not. Neither the
    gradients nor the hooks stay in the model after the call.

    The map has the resolution of the target layer: it is resampled to
    the length of the signal, but says no more than the layer does. The
    blocks ``cnn.ResNetBottleNeck_0_0`` to ``cnn.ResNetBottleNeck_3_0``
    of the backbone of ``ECG_CRNN_CONFIG`` end with one sample of
    activation for every 4, 16, 63 and 250 samples of the signal: the
    map of the last block says which 250 samples the model looked at,
    half a second at 500 Hz, and cannot tell one beat from the next,
    where the map of an earlier block has the detail of a beat. Take a
    layer whose samples stand for a stretch of the signal shorter than
    what you look for.

    Parameters
    ----------
    model : nn.Module
        The model, put in evaluation mode. Its output is read as
        ``(batch_size, n_classes)``, one output per class, or as one
        output per class per sample of the signal, for a model that
        labels the signal: ``(batch_size, seq_len, n_classes)``, or
        ``(batch_size, n_classes, seq_len)`` when `classes_last` is
        False. The output of a class is then its sum over the signal.
    feature_module : nn.Module
        The module of `model` in which the names of
        `target_layer_names` are looked up.
    target_layer_names : Sequence[str]
        Names of the modules whose activations make the map, as
        :meth:`~torch.nn.Module.get_submodule` takes them: a module of
        `feature_module` by its name, or a deeper one by a dotted name.
        Their activations must be ``(batch_size, channels, seq_len)``,
        or ``(batch_size, seq_len, channels)`` when
        `target_channel_last` is True.
    target_channel_last : bool, default False
        Whether the activations of the target layers have the channels
        last.
    device : str or torch.device, optional
        The device the model and the input are moved to. By default,
        the model stays where it is, and the input on its device.
    relu : bool, default True
        Whether to cut the map at 0, which keeps the samples that speak
        for the class. False keeps the negative values, which speak
        against the class.
    normalize : bool, default True
        Whether to scale the map to [0, 1].
    classes_last : bool, default True
        Whether the output of a model that labels the signal has the
        classes last, as ``(batch_size, seq_len, n_classes)``, the way
        the models of this package label a signal.

    .. versionchanged:: 0.0.34

        The class never returned a map, and raised on the models of
        this package: it indexed the activation of the target layer as
        if it had two spatial dimensions, and ran the top-level modules
        of the model one after the other instead of calling
        ``forward``. It returns the map of a class now, cut at 0 by
        default, scaled to run from 0 to 1 and resampled to the length
        of the signal; `relu` and `normalize` turn that off. The model
        is run by its own ``forward``. A batch is answered with a map
        per signal, a model that labels the signal is read too, and
        `device` no longer moves the model to the CPU unless it is
        given.

    Examples
    --------
    .. code-block:: python

        from torch_ecg.model_configs import ECG_CRNN_CONFIG
        from torch_ecg.models import ECG_CRNN, GradCam

        model = ECG_CRNN(classes=["N", "AF"], n_leads=12, config=ECG_CRNN_CONFIG)
        # the second block of the backbone: one sample of its activation for every 16 samples of the signal
        grad_cam = GradCam(model, model.cnn, ["ResNetBottleNeck_1_0"])
        cam = grad_cam(torch.randn(1, 12, 4000))  # of shape (4000,)
        cam = grad_cam(torch.randn(4, 12, 4000))  # of shape (4, 4000)
        cam = grad_cam(torch.randn(1, 12, 4000), index=1)  # of shape (4000,), for the class "AF"

    """

    __name__ = "GradCam"

    def __init__(
        self,
        model: nn.Module,
        feature_module: nn.Module,
        target_layer_names: Sequence[str],
        target_channel_last: bool = False,
        device: Optional[Union[str, torch.device]] = None,
        relu: bool = True,
        normalize: bool = True,
        classes_last: bool = True,
    ) -> None:
        self.model = model
        self.feature_module = feature_module
        self.target_layer_names = list(target_layer_names)
        self.target_channel_last = target_channel_last
        self.device = None if device is None else torch.device(device)
        self.relu = relu
        self.normalize = normalize
        self.classes_last = classes_last
        if not self.target_layer_names:
            raise ValueError("No target layer is given.")
        # a name that names no module raises here, and not at the first call
        self.target_layers = [feature_module.get_submodule(name) for name in self.target_layer_names]
        self.model.eval()
        if self.device is not None:
            self.model.to(self.device)

    def forward(self, input: Tensor) -> Tensor:
        """The output of the model for `input`."""
        return self.model(input)

    def __call__(self, input: Tensor, index: Union[int, Sequence[int], None] = None) -> np.ndarray:
        """Compute the map of one class for each signal.

        Parameters
        ----------
        input : Tensor
            The input of the model, of shape
            ``(batch_size, channels, seq_len)``.
        index : int or Sequence[int], optional
            The class whose map is computed: one class for all the
            signals, or one class per signal. By default, for each
            signal, the class with the largest output of the model; for
            a model that labels the signal, the outputs are summed over
            the signal before the largest is taken.

        Returns
        -------
        cam : numpy.ndarray
            The map, of shape ``(seq_len,)`` for one signal and
            ``(batch_size, seq_len)`` for several, of ``float32``.

        """
        if input.dim() != 3:
            raise ValueError(f"The input is of shape {tuple(input.shape)}, not (batch_size, channels, seq_len).")
        if self.device is not None:
            input = input.to(self.device)
        # the activations have to require a gradient for the gradients to be taken;
        # an input that requires one is enough, whatever the parameters of the model require
        input = input.detach().requires_grad_(True)

        activations = []
        hooks = [
            layer.register_forward_hook(lambda module, args, output: activations.append(output)) for layer in self.target_layers
        ]
        try:
            # the gradients are taken under `torch.no_grad()` too
            with torch.enable_grad():
                output = self.model(input)
                if len(activations) != len(self.target_layers):
                    raise RuntimeError(
                        f"The forward pass of the model gave {len(activations)} activations for {len(self.target_layers)} "
                        "target layers: a target layer is run more than once, or is not run at all. "
                        "Is `feature_module` a module that the forward pass of the model runs?"
                    )
                for name, activation in zip(self.target_layer_names, activations):
                    self._check_activation(name, activation)
                class_outputs = self._class_outputs(output, index)
                gradients = torch.autograd.grad(class_outputs.sum(), activations)
        finally:
            for hook in hooks:
                hook.remove()

        # the maps are numbers now: they are cut off from the graph of the model
        maps = torch.stack([self._map(activation.detach(), gradient) for activation, gradient in zip(activations, gradients)])
        if self.normalize:
            maps = self._scale(maps)
        maps = F.interpolate(maps, size=input.shape[-1], mode="linear", align_corners=False)
        cam = maps.mean(dim=0)
        if self.normalize:
            cam = self._scale(cam)
        cam = cam.cpu().numpy()
        return cam[0] if cam.shape[0] == 1 else cam

    @staticmethod
    def _check_activation(name: str, activation: Tensor) -> None:
        """Say what is wrong with the activation of a target layer, which is read from a Tensor of shape
        ``(batch_size, channels, seq_len)``."""
        if not isinstance(activation, Tensor):
            raise ValueError(
                f"The target layer {name!r} gives a {type(activation).__name__}, and its activation is read from a Tensor."
            )
        if activation.dim() != 3:
            raise ValueError(
                f"The activation of the target layer {name!r} is of shape {tuple(activation.shape)}, not "
                "(batch_size, channels, seq_len)."
            )

    @staticmethod
    def _scale(maps: Tensor) -> Tensor:
        """Scale each map to [0, 1], as the reference implementation does."""
        low, high = maps.amin(dim=-1, keepdim=True), maps.amax(dim=-1, keepdim=True)
        return (maps - low) / (high - low + 1e-7)

    def _class_outputs(self, output: Tensor, index: Union[int, Sequence[int], None]) -> Tensor:
        """The output of one class for each signal, of shape ``(batch_size,)``."""
        if not isinstance(output, Tensor):
            raise TypeError(f"The model returns a {type(output).__name__}, and the output of a class is read from a Tensor.")
        if output.dim() == 3:
            # a model that labels the signal: one output per class per sample of the signal
            if not self.classes_last:
                output = output.transpose(1, 2)
            summed, dim = output.sum(dim=1), -1
        elif output.dim() == 2:
            summed, dim = output, 1
        else:
            raise ValueError(
                f"The model returns a Tensor of shape {tuple(output.shape)}, not (batch_size, n_classes), "
                "(batch_size, seq_len, n_classes) or (batch_size, n_classes, seq_len)."
            )
        batch_size = output.shape[0]
        if index is None:
            index = summed.argmax(dim=1).tolist()
        elif isinstance(index, (int, np.integer)):
            index = [int(index)] * batch_size
        else:
            index = [int(class_index) for class_index in index]
        if len(index) != batch_size:
            raise ValueError(f"A class is given for each of {len(index)} signals, and the batch holds {batch_size}.")
        if not all(0 <= class_index < output.shape[-1] for class_index in index):
            raise ValueError(f"The model has {output.shape[-1]} classes, and a class asked for is not one of them: {index}.")
        columns = torch.as_tensor(index, device=output.device).view(batch_size, *((1,) * (output.dim() - 1)))
        class_outputs = output.gather(dim, columns.expand(*output.shape[:-1], 1)).squeeze(-1)
        return class_outputs.sum(dim=1) if class_outputs.dim() == 2 else class_outputs

    def _map(self, activation: Tensor, gradient: Tensor) -> Tensor:
        """The map of one target layer, of shape ``(batch_size, seq_len)`` with the seq_len of the layer."""
        if self.target_channel_last:
            activation, gradient = activation.transpose(1, 2), gradient.transpose(1, 2)
        weights = gradient.mean(dim=-1)
        cam = (weights[:, :, None] * activation).sum(dim=1)
        return cam.relu() if self.relu else cam
