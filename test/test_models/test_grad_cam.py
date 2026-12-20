"""
`GradCam` on a small model whose modules run one after the other: the map is the activation of each channel of the
target layer, weighted by the mean over the signal of the gradient of one class with respect to it.
"""

import numpy as np
import pytest
import torch
from torch import nn

from torch_ecg.models import GradCam

N_LEADS, SEQ_LEN, N_CHANNELS, N_CLASSES = 1, 100, 4, 3


class _Transpose(nn.Module):
    """Put the channels of a signal last, or first."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2)


class _Tiny(nn.Module):
    """A signal goes through two convolution blocks with `N_CHANNELS` output channels, then global average pooling and
    a linear layer give the `N_CLASSES` outputs. With `channels_last`, the last layer of the feature block puts the
    channels last, and the module `restore` puts them first again for the pooling."""

    def __init__(self, channels_last: bool = False) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(N_LEADS, N_CHANNELS, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(N_CHANNELS, N_CHANNELS, 5, padding=2),
            nn.ReLU(),
        )
        if channels_last:
            self.features.append(_Transpose())
        self.restore = _Transpose() if channels_last else nn.Identity()
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(N_CHANNELS, N_CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.restore(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def _map_by_hand(model: _Tiny, sig: torch.Tensor, index):
    """The map computed by hand: the activation of the last layer of `model.features`, caught by a hook, and the
    gradient of the output of class `index` with respect to it. `index` None takes the class with the largest output."""
    caught = []

    def catch(module, inp, out):
        caught.append(out)

    hook = model.features[-1].register_forward_hook(catch)
    try:
        output = model(sig)
        if index is None:
            index = int(output.argmax(dim=1))
        (gradient,) = torch.autograd.grad(output[0, index], caught[0])
    finally:
        hook.remove()
    activation, gradient = caught[0][0].detach().numpy(), gradient[0].numpy()
    # of shape (channels, seq_len) or (seq_len, channels): the mean over the signal, for each channel
    if activation.shape[0] == N_CHANNELS:
        weights, channels = gradient.mean(axis=-1), activation
    else:
        weights, channels = gradient.mean(axis=0), activation.T
    return (weights[:, None] * channels).sum(axis=0)


@pytest.mark.parametrize("channels_last", [False, True])
def test_grad_cam(channels_last: bool):
    """The map is the activation of each channel weighted by the mean of its gradient. It has the length of the signal
    at the target layer, whether the channels come first or last. It used to raise `IndexError` for either."""
    torch.manual_seed(0)
    model = _Tiny(channels_last)
    sig = torch.randn(1, N_LEADS, SEQ_LEN)
    grad_cam = GradCam(model, model.features, [str(len(model.features) - 1)], target_channel_last=channels_last)

    cam = grad_cam(sig, index=1)
    assert cam.shape == (SEQ_LEN,)
    np.testing.assert_allclose(cam, _map_by_hand(model, sig, 1), rtol=1e-4, atol=1e-6)

    # without `index`, the class is the one with the largest output
    np.testing.assert_allclose(grad_cam(sig), _map_by_hand(model, sig, None), rtol=1e-4, atol=1e-6)

    # the model was put in evaluation mode
    assert not model.training
