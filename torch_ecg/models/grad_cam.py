"""
1d analog grad cam,
in order to inspect attention area of the ECG deep models

References
----------
https://github.com/jacobgil/pytorch-grad-cam
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "GradCam",
]


class FeatureExtractor(object):
    """
    Class for extracting activations and
    registering gradients from targetted intermediate layers
    """

    def __init__(self, model: nn.Module, target_layers: Sequence[str]) -> None:
        """
        Parameters
        ----------
        model: Module,
        target_layers: sequence of str,

        """
        self.model = model
        self.target_layers = target_layers
        self.gradients = []

    def save_gradient(self, grad: Tensor) -> None:
        """ """
        self.gradients.append(grad)

    def __call__(self, x: Tensor) -> Tuple[List[Tensor], Tensor]:
        """ """
        outputs = []
        self.gradients = []
        for name, module in self.model._modules.items():
            x = module(x)
            if name in self.target_layers:
                x.register_hook(self.save_gradient)
                outputs.append(x)
        last_out = x
        return outputs, last_out


class ModelOutputs(object):
    """
    Class for making a forward pass, and getting:
    1. The network output.
    2. Activations from intermeddiate targetted layers.
    3. Gradients from intermeddiate targetted layers.

    """

    def __init__(self, model: nn.Module, feature_module: nn.Module, target_layers: Sequence[str]) -> None:
        """ """
        self.model = model
        self.feature_module = feature_module
        self.feature_extractor = FeatureExtractor(self.feature_module, target_layers)

    def get_gradients(self) -> List[Tensor]:
        """ """
        return self.feature_extractor.gradients

    def __call__(self, x: Tensor) -> Tuple[List[Tensor], Tensor]:
        """ """
        target_activations = []
        for name, module in self.model._modules.items():
            if module == self.feature_module:
                target_activations, x = self.feature_extractor(x)
            elif "avgpool" in name.lower():
                x = module(x)
                x = x.view(x.size(0), -1)
            else:
                x = module(x)

        return target_activations, x


class GradCam(object):
    """Gradient-weighted Class Activation Mapping for ECG models.

    Called with one signal, it returns the map of one class for that
    signal, as a :class:`numpy.ndarray` of the length of the signal at
    the target layers. The map is the activation of each channel of the
    last target layer, weighted by the mean over the signal of the
    gradient of the output of the class with respect to the channel,
    and summed over the channels. The class is given by `index` of the
    call, by default the one with the largest output of the model.

    The map is neither cut at 0 nor rescaled to [0, 1], as the
    reference implementation does: the negative values are kept, which
    tell against the class. :func:`numpy.maximum` with 0 gives the map
    of the reference.

    Parameters
    ----------
    model : nn.Module
        The model, put in evaluation mode and moved to `device`.
    feature_module : nn.Module
        The module of `model` that holds the target layers.
    target_layer_names : Sequence[str]
        Names of the modules of `feature_module` whose activations are
        looked at. The map is made from the last of them, in the order
        of the modules of `feature_module`.
    target_channel_last : bool, default False
        Whether the activations of the target layers have the channels
        last, as ``(batch_size, seq_len, channels)``, instead of
        ``(batch_size, channels, seq_len)``.
    device : str, default "cpu"
        The device the model and the input are moved to.

    Examples
    --------
    .. code-block:: python

        blocks = nn.Sequential(
            nn.Conv1d(1, 4, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(4, 4, 5, padding=2),
            nn.ReLU(),
        )
        model = nn.Sequential(blocks, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(4, 3))
        grad_cam = GradCam(model, feature_module=blocks, target_layer_names=["2"])
        cam = grad_cam(torch.randn(1, 1, 500))  # of shape (500,)

    .. note::

        The model has to run its top-level modules one after the other,
        in the order of ``model._modules``, as the model of the example
        does: `feature_module` is one of these modules, and each name
        in `target_layer_names` names a module of it. A model whose
        top-level modules are connected otherwise, as the CNN backbones
        of this package are, is not supported.

    """

    __name__ = "GradCam"

    def __init__(
        self,
        model: nn.Module,
        feature_module: nn.Module,
        target_layer_names: Sequence[str],
        target_channel_last: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.feature_module = feature_module
        self.target_layer_names = target_layer_names
        self.target_channel_last = target_channel_last
        self.device = torch.device(device)

        self.model.eval()
        self.model.to(self.device)
        self.extractor = ModelOutputs(self.model, self.feature_module, self.target_layer_names)

    def forward(self, input: Tensor) -> Tensor:
        """ """
        return self.model(input)

    def __call__(self, input: Tensor, index: Optional[int] = None) -> np.ndarray:
        """Compute the map of one class for one signal.

        Parameters
        ----------
        input : Tensor
            The input of the model, of shape ``(1, channels, seq_len)``:
            one signal, since the map is made for the first sample of
            the batch only.
        index : int, optional
            The index of the class whose map is computed. By default,
            the class with the largest output of the model.

        Returns
        -------
        cam : numpy.ndarray
            The map, of shape ``(seq_len,)``, with `seq_len` the length
            of the signal at the target layers.

        """
        # output of shape (batch_size (=1), n_classes)
        features, output = self.extractor(input.to(self.device))
        n_classes = output.shape[-1]

        if index is None:
            index = np.argmax(output.detach().cpu().numpy()[0])

        one_hot = np.zeros((1, n_classes), dtype=np.float32)
        one_hot[0][index] = 1
        one_hot = torch.from_numpy(one_hot).requires_grad_(True).to(self.device)
        one_hot = torch.sum(one_hot * output)

        self.feature_module.zero_grad()
        self.model.zero_grad()
        one_hot.backward(retain_graph=True)

        # of shape (batch_size (=1), channels, seq_len) or (batch_size (=1), seq_len, channels)
        grads_val = self.extractor.get_gradients()[-1].detach().cpu().numpy()

        # of shape (batch_size (=1), channels, seq_len) or (batch_size (=1), seq_len, channels)
        target = features[-1]
        # of shape (channels, seq_len) or (seq_len, channels)
        target = target.detach().cpu().numpy()[0, :]

        if self.target_channel_last:
            # the mean over the signal, for each channel
            weights = np.mean(grads_val, axis=-2)[0, :]
            target = target.T
        else:
            weights = np.mean(grads_val, axis=-1)[0, :]
        # of shape (seq_len,)
        cam = np.zeros(target.shape[1], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * target[i]

        return cam
