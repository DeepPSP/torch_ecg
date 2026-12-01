"""
==========================================
Building a dataset and inspecting a batch
==========================================

This example builds the training and validation datasets of the CinC Challenge
2021 classification task on a temporary copy of the sample data, draws one
batch through a :class:`~torch.utils.data.DataLoader`, and inspects the class
distribution of the two splits.

:class:`~torch_ecg.databases.datasets.CINC2021Dataset` joins a database reader
with the preprocessing and the label definitions of the task.  Its
configuration, :data:`~torch_ecg.databases.datasets.CINC2021TrainCfg`, holds
everything the task depends on: the leads and the input length, the split
ratio, the classes together with their weights, and the preprocessing steps.
"""

import contextlib
import io
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

import torch_ecg
from torch_ecg.databases.datasets import CINC2021Dataset, CINC2021TrainCfg
from torch_ecg.utils import seed_everything
from torch_ecg.utils.utils_nn import default_collate_fn

matplotlib.use("Agg")  # headless rendering, deterministic on CI

seed_everything(42)  # fixes the random train/validation split below


REPO_ROOT = Path(torch_ecg.__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "sample-data" / "cinc2021"

# %%
# Preparing the data directory
# ----------------------------
# The reader and the dataset store derived files next to the records (the
# resampled signals, the train/validation split, ...), so the sample data is
# first copied to a temporary directory, which keeps the repository checkout
# unchanged.
tmp_dir = tempfile.TemporaryDirectory(prefix="torch_ecg-gallery-")
db_dir = Path(tmp_dir.name) / "cinc2021"
db_dir.mkdir()
for record in SAMPLE_DIR.iterdir():
    if record.suffix in (".hea", ".mat"):
        shutil.copy(record, db_dir / record.name)
print(f"{len(list(db_dir.glob('*.mat')))} records copied to a temporary directory")

# %%
# Building the datasets
# ---------------------
# The same configuration serves both splits; the ``training`` flag selects one
# of them.  With ``lazy=False`` the signals are loaded into memory when the
# dataset is built, otherwise they are read from disk by ``__getitem__``.
config = deepcopy(CINC2021TrainCfg)
config.db_dir = db_dir

# the reader and the dataset report their progress on the console; the
# output is discarded here
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    train_set = CINC2021Dataset(config, training=True, lazy=False)
    val_set = CINC2021Dataset(config, training=False, lazy=False)

print(f"training set:   {len(train_set)} records")
print(f"validation set: {len(val_set)} records")
print(f"number of classes: {train_set.n_classes}")

signal, label = train_set[0]
print(f"one item: signal of shape {signal.shape}, label vector of shape {label.shape}")

# %%
# The label is a multi-hot vector: several statements can hold for one record,
# and its entries are indexed by ``all_classes``.
record = train_set.records[0]
print(f"record {record}")
print(f"statements: {[name for name, value in zip(train_set.all_classes, label) if value > 0]}")

# %%
# Drawing a batch
# ---------------
# :func:`~torch_ecg.utils.utils_nn.default_collate_fn` stacks the items of a
# batch into tensors.  The signal of every record has been brought to the
# configured input length, so a batch is a tensor of shape
# ``(batch, n_leads, siglen)``.
loader = DataLoader(train_set, batch_size=4, shuffle=True, collate_fn=default_collate_fn)
signals, labels = next(iter(loader))
print(f"signals: {tuple(signals.shape)}, {signals.dtype}")
print(f"labels:  {tuple(labels.shape)}, {labels.dtype}")

# %%
# Class distribution
# ------------------
# The sample data holds 50 records, of which a few classes take the major
# share, and most of the 26 classes do not occur at all.  The split is random
# subject to the seed, hence the validation set contains classes that the
# training set lacks, and vice versa.
class_counts = {
    "training": train_set.labels.sum(axis=0),
    "validation": val_set.labels.sum(axis=0),
}
present = np.where(sum(class_counts.values()) > 0)[0]
class_names = np.array(train_set.all_classes)[present]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(len(present))
width = 0.38
for offset, (part, counts) in enumerate(class_counts.items()):
    axes[0].bar(x + (offset - 0.5) * width, counts[present], width, label=part)
axes[0].set_xticks(x, class_names, rotation=60)
axes[0].set_ylabel("records")
axes[0].set_title("Records per class")
axes[0].legend(frameon=False)

# the signals are z-score normalized per record by the preprocessing
# configuration; a short window is shown so that the waveforms resolve
record = val_set.records[0]
index = val_set.records.index(record)
window = 3 * config.fs
time = np.arange(window) / config.fs
axes[1].plot(time, val_set.signals[index, 1, :window], lw=0.9)
axes[1].set_xlim(time[0], time[-1])
axes[1].set_xlabel("time (s)")
axes[1].set_ylabel(f"lead {config.leads[1]} (normalized)")
axes[1].set_title(f"Validation record {record}, first 3 s")
fig.tight_layout()

tmp_dir.cleanup()
