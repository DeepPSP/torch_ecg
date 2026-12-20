"""
`GradCam`: the map of the outputs a model gives, whatever the model does inside, computed the way the reference
implementation computes it.
"""

from copy import deepcopy

import numpy as np
import pytest
import torch
from scipy.ndimage import zoom
from torch import nn

from torch_ecg.model_configs import ECG_CRNN_CONFIG, ECG_SEQ_LAB_NET_CONFIG, ECG_UNET_VANILLA_CONFIG
from torch_ecg.models import ECG_CRNN, ECG_SEQ_LAB_NET, ECG_UNET, GradCam

N_LEADS, SEQ_LEN, N_CHANNELS, N_CLASSES = 1, 100, 4, 3
_BACKBONES = [
    "resnet_18",
    "resnet_nature_comm_bottle_neck_se",
    "vgg16",
    "mobilenet_v1",
    "densenet_vanilla",
    "xception_vanilla",
    "multi_scopic",
    "regnet_S",
]


class _Transpose(nn.Module):
    """Put the channels of a signal last, or first."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2)


class _Tiny(nn.Module):
    """A signal goes through two convolution blocks, with `first_channels` output channels in the first and
    `N_CHANNELS` in the second, then global average pooling and a linear layer give the `N_CLASSES` outputs. `stride`
    is that of the first convolution; with `channels_last`, the last layer of the feature block puts the channels
    last."""

    def __init__(self, stride: int = 1, channels_last: bool = False, first_channels: int = N_CHANNELS) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(N_LEADS, first_channels, 5, padding=2, stride=stride),
            nn.ReLU(),
            nn.Conv1d(first_channels, N_CHANNELS, 5, padding=2),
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


class _Where(nn.Module):
    """Says whether a signal holds a bump upwards or downwards: one filter is the picture of an upward bump and one
    of a downward bump, and the output of a class is the mean over the signal of the positive answer of its filter."""

    def __init__(self, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 2, kernel_size=9, padding=4, stride=stride, bias=False)
        with torch.no_grad():
            bump = torch.exp(-(((torch.arange(9, dtype=torch.float32) - 4) / 2.0) ** 2))
            self.conv.weight[0, 0] = bump
            self.conv.weight[1, 0] = -bump

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).relu().mean(dim=-1)


class _Amount(nn.Module):
    """Says how much signal there is: the signal goes through one convolution without bias and a sigmoid, which leaves
    one value in (0, 1) at every sample, and the outputs of the two classes are the mean of these values over the
    signal, and one minus it."""

    def __init__(self, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(N_LEADS, 1, 5, padding=2, stride=stride, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        amount = self.sigmoid(self.conv(x))[:, 0].mean(dim=-1)
        return torch.stack([amount, 1 - amount], dim=1)


class _Labeler(nn.Module):
    """Labels each sample of a signal with `N_CLASSES` outputs, the classes last or, without `classes_last`, first."""

    def __init__(self, classes_last: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv1d(N_LEADS, N_CLASSES, 5, padding=2)
        self.classes_last = classes_last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.conv(x)
        return output.transpose(1, 2) if self.classes_last else output


class _Unsqueeze(nn.Module):
    """Gives an output of one more dimension than `GradCam` reads."""

    def __init__(self) -> None:
        super().__init__()
        self.identity = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.identity(x).unsqueeze(1)


class _Tuple(nn.Module):
    """Gives its output in a tuple, which `GradCam` does not read."""

    def __init__(self) -> None:
        super().__init__()
        self.tiny = _Tiny()

    def forward(self, x: torch.Tensor) -> tuple:
        return self.tiny(x), None


class _Recurrent(nn.Module):
    """Has a recurrent layer for target layer, which answers a tuple."""

    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.RNN(N_LEADS, N_CHANNELS, batch_first=True)
        self.classifier = nn.Linear(N_CHANNELS, N_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x.transpose(1, 2))
        return self.classifier(output.mean(dim=1))


def _bump(length: int, center: float) -> torch.Tensor:
    """A signal of zeros with a bump of width 2 samples at `center`."""
    time = torch.arange(length, dtype=torch.float32)
    return torch.exp(-(((time - center) / 2.0) ** 2))


def _resample_by_hand(values, length: int):
    """Linear interpolation of the last axis of `values` to `length` points, with a point of `values` standing for as
    long a stretch as any other."""
    values = np.asarray(values, dtype=np.float64)
    n = values.shape[-1]
    targets = (np.arange(length) + 0.5) * n / length - 0.5
    return np.apply_along_axis(lambda line: np.interp(targets, np.arange(n), line), -1, values)


def _map_by_hand(
    model, sig, feature_module, names, index=None, channel_last=False, classes_last=True, relu=True, normalize=True
):
    """The map computed by hand, without `GradCam`. The activations of the target layers, found by their names in
    `feature_module`, are caught by hooks; the gradients of the output of the class are taken with
    `torch.autograd.grad`; the rest is numpy."""
    caught = {}
    handles = [
        feature_module.get_submodule(name).register_forward_hook(
            lambda module, inp, out, name=name: caught.__setitem__(name, out)
        )
        for name in names
    ]
    try:
        output = model(sig)
        if output.dim() == 3 and not classes_last:
            output = output.transpose(1, 2)
        summed = output.sum(dim=1) if output.dim() == 3 else output
        classes = summed.argmax(dim=-1) if index is None else torch.as_tensor([index] * len(output))
        rows = torch.arange(len(output))
        class_outputs = output[rows, :, classes].sum(dim=1) if output.dim() == 3 else output[rows, classes]
        gradients = torch.autograd.grad(class_outputs.sum(), list(caught.values()))
    finally:
        for handle in handles:
            handle.remove()
    maps = []
    for activation, gradient in zip(caught.values(), gradients):
        if channel_last:
            activation, gradient = activation.transpose(1, 2), gradient.transpose(1, 2)
        cam = (gradient.mean(dim=-1)[:, :, None] * activation).sum(dim=1)
        if relu:
            cam = cam.clamp(min=0)
        cam = cam.detach().double().numpy()
        if normalize:
            cam = _scale_by_hand(cam)
        maps.append(_resample_by_hand(cam, sig.shape[-1]))
    mean = np.mean(maps, axis=0)
    if normalize:
        mean = _scale_by_hand(mean)
    return mean[0] if mean.shape[0] == 1 else mean


def _scale_by_hand(values):
    """The smallest value taken off each map, which is then divided by its largest: a map runs from 0 to 1, whether or
    not it touched 0 before."""
    values = values - values.min(axis=-1, keepdims=True)
    return values / (values.max(axis=-1, keepdims=True) + 1e-7)


def _scale_as_the_reference(cam, target_size=None):
    """`scale_cam_image` of the reference."""
    result = []
    for img in cam:
        img = img - np.min(img)
        img = img / (1e-7 + np.max(img))
        if target_size is not None:
            img = zoom(np.float32(img), [(t_s / i_s) for i_s, t_s in zip(img.shape, target_size[::-1])])
        result.append(img)
    return np.float32(result)


def _map_as_the_reference(model, sig, feature_module, names, categories):
    """The map as pytorch-grad-cam computes it, transcribed from its `base_cam.py`, `grad_cam.py` and `utils/image.py`
    of 2026-12-13, for target layers as long as the signal, where its resampling changes nothing. It works as the
    reference does: the gradients are caught by hooks on the outputs of the target layers, and taken with `backward`."""
    activations, gradients = [], []

    def save_gradient(module, inp, output):
        def _store(grad):
            gradients.insert(0, grad.detach())

        output.register_hook(_store)

    handles = []
    for name in names:
        module = feature_module.get_submodule(name)
        handles += [
            module.register_forward_hook(lambda module, inp, output: activations.append(output.detach())),
            module.register_forward_hook(save_gradient),
        ]
    try:
        outputs = model(sig)
        model.zero_grad()
        sum(output[category] for output, category in zip(outputs, categories)).backward(retain_graph=True)
    finally:
        for handle in handles:
            handle.remove()
    target_size = (sig.shape[-1],)
    cams = []
    for activation, gradient in zip(activations, gradients):
        weights = gradient.numpy().mean(axis=2)  # GradCAM.get_cam_weights, for a signal
        cam = (weights[:, :, None] * activation.numpy()).sum(axis=1)  # BaseCAM.get_cam_image
        cams.append(_scale_as_the_reference(np.maximum(cam, 0), target_size)[:, None, :])  # compute_cam_per_layer
    result = np.maximum(np.concatenate(cams, axis=1), 0).mean(axis=1)  # aggregate_multi_layers
    return _scale_as_the_reference(result)


def _model_of_the_package(name):
    """One of the models of the package, with the module and the names in it that `GradCam` is given."""
    if name.startswith("ECG_CRNN/"):
        config = deepcopy(ECG_CRNN_CONFIG)
        config.cnn.name = name.split("/", 1)[1]
        model = ECG_CRNN(classes=["N", "AF"], n_leads=12, config=config)
        return model, model, ["cnn"]
    if name == "ECG_UNET":
        model = ECG_UNET(classes=["N", "AF"], n_leads=12, config=deepcopy(ECG_UNET_VANILLA_CONFIG))
        return model, model, ["out_conv"]
    model = ECG_SEQ_LAB_NET(classes=["N", "AF"], n_leads=12, config=deepcopy(ECG_SEQ_LAB_NET_CONFIG))
    return model, model, ["cnn"]


@pytest.mark.parametrize("channels_last", [False, True])
def test_map_by_hand(channels_last: bool):
    """The map is the activation of each channel of the target layer, weighted by the mean over the signal of its
    gradient, then cut at 0, scaled to [0, 1] and resampled to the length of the signal. Without the cut and the
    scaling, it is the weighted sum itself, with negative values among them."""
    torch.manual_seed(0)
    model = _Tiny(channels_last=channels_last)
    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    name = str(len(model.features) - 1)

    grad_cam = GradCam(model, model.features, [name], target_channel_last=channels_last)
    assert grad_cam(sig).shape == (2, SEQ_LEN)
    assert grad_cam(sig[:1]).shape == (SEQ_LEN,)
    by_hand = _map_by_hand(model, sig, model.features, [name], channel_last=channels_last)
    np.testing.assert_allclose(grad_cam(sig), by_hand, rtol=1e-4, atol=1e-6)
    by_hand_one = _map_by_hand(model, sig[:1], model.features, [name], channel_last=channels_last)
    np.testing.assert_allclose(grad_cam(sig[:1]), by_hand_one, rtol=1e-4, atol=1e-6)

    raw = GradCam(model, model.features, [name], target_channel_last=channels_last, relu=False, normalize=False)(sig)
    assert raw.min() < 0 < raw.max()
    raw_by_hand = _map_by_hand(model, sig, model.features, [name], channel_last=channels_last, relu=False, normalize=False)
    np.testing.assert_allclose(raw, raw_by_hand, rtol=1e-4, atol=1e-6)


def test_the_device_given_and_the_output_of_the_model():
    """With `device` given, the model and the input are moved to it, and the map is the same as without. ``forward``
    gives the output of the model for the input."""
    torch.manual_seed(0)
    model = _Tiny()
    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    cam = GradCam(model, model.features, ["3"])(sig)

    moved = deepcopy(model)
    grad_cam = GradCam(moved, moved.features, ["3"], device="cpu")
    np.testing.assert_allclose(grad_cam(sig), cam, rtol=1e-6)
    with torch.no_grad():
        output = moved(sig)
    torch.testing.assert_close(grad_cam.forward(sig), output)


@pytest.mark.parametrize("first_channels", [N_CHANNELS, N_CHANNELS // 2])
def test_several_target_layers_as_the_reference_implementation(first_channels: int):
    """With several target layers, the map of each is cut at 0 and scaled to [0, 1] on its own, and the mean of the
    maps is scaled again: the way pytorch-grad-cam computes it. Each activation is weighted by its own gradient,
    whether the target layers have the same number of channels or not. The class is the one with the largest output
    of the model for each signal, unless one is given."""
    torch.manual_seed(0)
    model = _Tiny(first_channels=first_channels)
    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    names = ["1", "3"]
    with torch.no_grad():
        categories = model(sig).argmax(dim=-1).tolist()

    cam = GradCam(model, model.features, names)(sig)
    assert cam.shape == (2, SEQ_LEN)
    np.testing.assert_allclose(cam, _map_as_the_reference(model, sig, model.features, names, categories), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(cam, _map_by_hand(model, sig, model.features, names), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(GradCam(model, model.features, names)(sig, index=categories), cam, rtol=1e-4, atol=1e-6)
    # the mean of the maps of the two layers, each computed on its own, is not the map of one of them
    alone = [GradCam(model, model.features, [name])(sig, index=categories) for name in names]
    assert not np.allclose(cam, alone[0]) and not np.allclose(cam, alone[1])


def test_resampled_to_the_length_of_the_signal():
    """The map has the length of the signal, whether the target layer makes the signal shorter or not. A target layer
    of one sample gives the same value all along the signal."""
    torch.manual_seed(0)
    model = _Tiny(stride=2)
    sig = torch.randn(1, N_LEADS, SEQ_LEN)
    name = str(len(model.features) - 1)
    with torch.no_grad():
        assert model.features(sig).shape[-1] == SEQ_LEN // 2

    cam = GradCam(model, model.features, [name])(sig)
    assert cam.shape == (SEQ_LEN,)
    np.testing.assert_allclose(cam, _map_by_hand(model, sig, model.features, [name]), rtol=1e-4, atol=1e-6)

    cam = GradCam(model, model, ["avgpool"], normalize=False)(sig)
    assert cam.shape == (SEQ_LEN,)
    np.testing.assert_allclose(cam, cam[0], rtol=1e-6)


def test_a_batch_and_a_class_per_signal():
    """Each signal of a batch gets the map it gets on its own. The class is one for the batch, or one per signal."""
    torch.manual_seed(0)
    model = _Where()
    up = _bump(200, 50).view(1, 1, 200)
    down = (-_bump(200, 150)).view(1, 1, 200)
    batch = torch.cat([up, down])
    grad_cam = GradCam(model, model, ["conv"])

    cam = grad_cam(batch)
    assert cam.shape == (2, 200)
    np.testing.assert_allclose(cam[0], grad_cam(up), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(cam[1], grad_cam(down), rtol=1e-5, atol=1e-6)
    assert cam[0].argmax() == 50 and cam[1].argmax() == 150

    # one class for the batch
    np.testing.assert_allclose(grad_cam(batch, index=1)[1], grad_cam(down, index=1), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grad_cam(batch, index=1)[0], grad_cam(up, index=1), rtol=1e-5, atol=1e-6)
    # one class per signal
    np.testing.assert_allclose(grad_cam(batch, index=[1, 0])[1], grad_cam(down, index=0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grad_cam(batch, index=[1, 0])[0], grad_cam(up, index=1), rtol=1e-5, atol=1e-6)
    # the map of a class says nothing where the bump of its kind is not
    assert grad_cam(up, index=1).max() == 0


def test_a_class_follows_its_part_of_the_signal():
    """On a model that says whether a signal holds a bump upwards or downwards: the map of a class falls where the
    bump of its kind is, and nowhere else. Whether the target layer is as long as the signal, or half as long."""
    sig = (_bump(200, 50) - 2 * _bump(200, 150)).view(1, 1, 200)
    for stride in [1, 2]:
        model = _Where(stride)
        grad_cam = GradCam(model, model, ["conv"])
        for index, center in [(0, 50), (1, 150)]:
            cam = grad_cam(sig, index=index)
            assert cam.shape == (200,)
            assert cam.min() >= 0 and cam.max() == pytest.approx(1, abs=1e-5)
            assert abs(int(cam.argmax()) - center) <= 1
            assert cam[center - 10 : center + 11].sum() >= 0.99 * cam.sum()
        # by default, the class with the largest output: that of the larger bump, the downward one
        np.testing.assert_allclose(grad_cam(sig), grad_cam(sig, index=1), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("stride", [1, 2])
def test_a_map_positive_all_along_the_signal(stride: int):
    """The map of a class is cut at 0, but it need not touch 0: its smallest value is taken off before it is divided
    by its largest, the way the reference implementation does, so that a map does run from 0 to 1. On a model that
    says how much signal there is, the map of a class is the value of its only channel at every sample, which is
    positive all along the signal, whether the target layer is as long as the signal, or half as long."""
    torch.manual_seed(0)
    model = _Amount(stride)
    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    with torch.no_grad():
        values = model.sigmoid(model.conv(sig))[:, 0]
    assert values.min() > 0

    # without the cut and the scaling, the map is the value divided by the length of the target layer: the gradient
    # of the output of the class with respect to a sample of the channel is 1 over that length
    raw = GradCam(model, model, ["sigmoid"], relu=False, normalize=False)(sig, index=0)
    assert raw.shape == (2, SEQ_LEN) and raw.min() > 0
    np.testing.assert_allclose(raw, _resample_by_hand(values.numpy() / values.shape[-1], SEQ_LEN), rtol=1e-5, atol=1e-9)
    # the other class speaks against the signal: its map is negative all along the signal, and the cut leaves nothing
    assert GradCam(model, model, ["sigmoid"], relu=False, normalize=False)(sig, index=1).max() < 0
    assert GradCam(model, model, ["sigmoid"])(sig, index=1).max() == 0

    cam = GradCam(model, model, ["sigmoid"])(sig, index=0)
    assert cam.shape == (2, SEQ_LEN)
    np.testing.assert_allclose(cam.min(axis=1), 0, atol=1e-6)
    np.testing.assert_allclose(cam.max(axis=1), 1, atol=1e-6)
    if stride == 1:
        # the map is the channel itself, scaled
        low, high = values.min(dim=-1, keepdim=True).values, values.max(dim=-1, keepdim=True).values
        np.testing.assert_allclose(cam, ((values - low) / (high - low)).numpy(), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(cam, _map_as_the_reference(model, sig, model, ["sigmoid"], [0, 0]), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(cam, _map_by_hand(model, sig, model, ["sigmoid"], index=0), rtol=1e-4, atol=1e-6)


def test_a_model_that_labels_the_signal():
    """For a model that gives one output per class per sample of the signal, the output of a class is its sum over the
    signal, whether the model gives its classes last, as the models of this package do, or first."""
    torch.manual_seed(0)
    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    for classes_last in [True, False]:
        model = _Labeler(classes_last=classes_last)
        grad_cam = GradCam(model, model, ["conv"], classes_last=classes_last)

        assert grad_cam(sig, index=2).shape == (2, SEQ_LEN)
        np.testing.assert_allclose(
            grad_cam(sig, index=2),
            _map_by_hand(model, sig, model, ["conv"], index=2, classes_last=classes_last),
            rtol=1e-4,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            grad_cam(sig), _map_by_hand(model, sig, model, ["conv"], classes_last=classes_last), rtol=1e-4, atol=1e-6
        )
        # read as if the classes were on the other axis, the output gives another map
        other = GradCam(model, model, ["conv"], classes_last=not classes_last)(sig, index=2)
        assert not np.allclose(grad_cam(sig, index=2), other)


def test_leaves_the_model_as_it_was():
    """The map needs gradients, but they are taken of the output of the class alone: the gradients the parameters had
    are kept, the hooks are removed, and the input is left alone. The gradients are taken under `torch.no_grad` too,
    and for a model whose parameters require none. The model is put in evaluation mode."""
    torch.manual_seed(0)
    model = _Tiny()
    frozen = deepcopy(model).requires_grad_(False)
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 7.0)
    grad_cam = GradCam(model, model.features, ["3"])
    frozen_cam = GradCam(frozen, frozen.features, ["3"])
    assert not model.training

    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    hooks = len(model.features[3]._forward_hooks)
    with torch.no_grad():
        cam = grad_cam(sig)
    assert len(model.features[3]._forward_hooks) == hooks
    assert all(torch.equal(parameter.grad, torch.full_like(parameter, 7.0)) for parameter in model.parameters())
    assert not sig.requires_grad and sig.grad is None

    cam_frozen = frozen_cam(sig)
    assert not any(parameter.requires_grad for parameter in frozen.parameters())
    np.testing.assert_allclose(cam_frozen, cam, rtol=1e-6)


@pytest.mark.parametrize("name", [f"ECG_CRNN/{backbone}" for backbone in _BACKBONES] + ["ECG_UNET", "ECG_SEQ_LAB_NET"])
def test_on_the_models_of_the_package(name: str):
    """On the models of this package, with their last convolutional module for target layer: the map has the length
    of the signal and lies in [0, 1]; it is the map of the output the model gives, as a computation by hand from that
    output shows; and the model gives the same output after as before."""
    torch.manual_seed(0)
    model, feature_module, names = _model_of_the_package(name)
    model.eval()
    sig = torch.randn(2, 12, 400)
    with torch.no_grad():
        before = model(sig)

    cam = GradCam(model, feature_module, names)(sig)

    assert cam.shape == (2, 400)
    # scaled to run from 0 to 1, but for a map that the cut leaves nothing of, which stays all zeros
    assert np.isfinite(cam).all() and (cam.min(axis=1) == 0).all()
    assert np.all((cam.max(axis=1) == 0) | np.isclose(cam.max(axis=1), 1, atol=1e-5))
    np.testing.assert_allclose(cam, _map_by_hand(model, sig, feature_module, names), rtol=1e-4, atol=1e-6)
    # the weighted sums before the cut at 0, which leaves nothing of a map of a model at its initial weights at times
    raw = GradCam(model, feature_module, names, relu=False, normalize=False)(sig)
    assert np.abs(raw).max() > 0
    np.testing.assert_allclose(
        raw, _map_by_hand(model, sig, feature_module, names, relu=False, normalize=False), rtol=1e-4, atol=1e-6
    )
    with torch.no_grad():
        after = model(sig)
    torch.testing.assert_close(after, before)


def test_says_what_is_wrong():
    """A name that names no module, a batch and a class per signal that do not match, a class the model has not, an
    input, an output or an activation that is not read, and target layers the forward pass does not run."""
    model = _Tiny()
    sig = torch.randn(2, N_LEADS, SEQ_LEN)
    with pytest.raises(AttributeError):
        GradCam(model, model.features, ["no_such_layer"])
    with pytest.raises(ValueError, match="No target layer"):
        GradCam(model, model.features, [])
    grad_cam = GradCam(model, model.features, ["3"])
    with pytest.raises(ValueError, match=r"of shape \(100,\), not \(batch_size, channels, seq_len\)"):
        grad_cam(torch.randn(SEQ_LEN))
    with pytest.raises(ValueError, match="has 3 classes"):
        grad_cam(sig, index=3)
    with pytest.raises(ValueError, match="for each of 1 signals, and the batch holds 2"):
        grad_cam(sig, index=[0])
    with pytest.raises(RuntimeError, match="gave 0 activations for 1 target layers"):
        GradCam(model, _Tiny().features, ["3"])(sig)
    # the linear layer gives an output per class, not an activation with channels and samples, and the layer is named
    with pytest.raises(ValueError, match=r"activation of the target layer 'classifier\.1' is of shape \(2, 3\)"):
        GradCam(model, model, ["classifier.1"])(sig)
    # with several target layers too
    with pytest.raises(ValueError, match=r"activation of the target layer 'classifier\.1' is of shape \(2, 3\)"):
        GradCam(model, model, ["avgpool", "classifier.1"])(sig)
    recurrent = _Recurrent()
    with pytest.raises(ValueError, match="target layer 'rnn' gives a tuple"):
        GradCam(recurrent, recurrent, ["rnn"])(sig)
    unsqueeze = _Unsqueeze()
    with pytest.raises(ValueError, match=r"returns a Tensor of shape \(2, 1, 1, 100\)"):
        GradCam(unsqueeze, unsqueeze, ["identity"])(sig)
    gives_a_tuple = _Tuple()
    with pytest.raises(TypeError, match="returns a tuple"):
        GradCam(gives_a_tuple, gives_a_tuple.tiny.features, ["3"])(sig)
