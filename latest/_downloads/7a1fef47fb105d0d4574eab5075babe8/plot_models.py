"""
==================================================
Assembling models and checking their output shapes
==================================================

This example assembles :class:`~torch_ecg.models.ECG_CRNN` classifiers with
each of the backbone configurations shipped with the library, and compares
three representative models by their output shapes.

Every block and every model provides ``compute_output_shape(seq_len,
batch_size)``, which returns the shape of the output for an input of the
given length without a forward pass.  Models rely on it to size the blocks
that follow a backbone, and it allows a configuration to be checked before
any data is loaded.
"""

from copy import deepcopy

import matplotlib
import matplotlib.pyplot as plt
import torch

from torch_ecg.model_configs import ECG_CRNN_CONFIG, ECG_SEQ_LAB_NET_CONFIG, ECG_UNET_VANILLA_CONFIG
from torch_ecg.models import ECG_CRNN, ECG_SEQ_LAB_NET, ECG_UNET

matplotlib.use("Agg")  # headless rendering, deterministic on CI

N_LEADS = 12
N_CLASSES = 5
SEQ_LEN = 5000  # 10 s at 500 Hz
BATCH_SIZE = 2
CLASSES = [f"class_{idx}" for idx in range(N_CLASSES)]

# %%
# Backbones of the C(R)NN classifier
# ----------------------------------
# :class:`~torch_ecg.models.ECG_CRNN` selects its convolutional backbone and
# its attention block by name.  ``cnn.name`` refers to one entry of the
# ``cnn`` section of the configuration, which holds the hyper-parameters of a
# backbone registered in :data:`~torch_ecg.models.BACKBONES`; ``attn.name``
# refers to an entry of the ``attn`` section in the same way.  The entries
# differ in the network family and in its width, hence in the number of
# trainable parameters, while the output of the classifier is unaffected.

config = deepcopy(ECG_CRNN_CONFIG)
print(f"default backbone: {config.cnn.name}")
print(f"default attention: {config.attn.name}")

backbones = []
for name in config.cnn:
    if name == "name":
        continue
    config.cnn.name = name
    model = ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=config)
    shape = tuple(model.compute_output_shape(SEQ_LEN, BATCH_SIZE))
    assert shape == (BATCH_SIZE, N_CLASSES)
    backbones.append((name, sum(p.numel() for p in model.parameters())))

print(f"{len(backbones)} backbone configurations, output shape {shape} for each")

# %%
backbones.sort(key=lambda item: item[1])
names = [name for name, _ in backbones]
sizes = [n_params / 1e6 for _, n_params in backbones]

fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(names, sizes)
ax.set_xscale("log")
ax.set_xlabel("trainable parameters (millions)")
ax.set_title(f"ECG_CRNN with each backbone configuration\n({N_LEADS} leads, {N_CLASSES} classes)")
fig.tight_layout()

# %%
# Output shapes of the model families
# -----------------------------------
# The models return tensors of different shapes for the same input: the
# classifier one vector per record, the sequence labelling model one vector
# per output position (every 8 samples), and the delineation model one vector
# per sample.  The computed shapes are compared with a forward pass.

x = torch.randn(BATCH_SIZE, N_LEADS, SEQ_LEN)
print(f"input of shape {tuple(x.shape)}")
print(f"{'model':16s}{'compute_output_shape':24s}{'forward pass':24s}parameters")
for model in (
    ECG_CRNN(classes=CLASSES, n_leads=N_LEADS, config=deepcopy(ECG_CRNN_CONFIG)),
    ECG_SEQ_LAB_NET(classes=CLASSES, n_leads=N_LEADS, config=deepcopy(ECG_SEQ_LAB_NET_CONFIG)),
    ECG_UNET(classes=CLASSES, n_leads=N_LEADS, config=deepcopy(ECG_UNET_VANILLA_CONFIG)),
):
    model.eval()
    with torch.no_grad():
        output = model(x)
    computed = tuple(model.compute_output_shape(SEQ_LEN, BATCH_SIZE))
    assert computed == tuple(output.shape)
    print(
        f"{type(model).__name__:16s}{str(computed):24s}{str(tuple(output.shape)):24s}{sum(p.numel() for p in model.parameters()):,}"
    )

# %%
# ``forward`` returns scores without a task-specific interpretation.  Turning
# them into predictions is left to ``inference`` of a subclass for the task
# at hand, as shown in :doc:`the training example </auto_examples/plot_train_tiny>`.
