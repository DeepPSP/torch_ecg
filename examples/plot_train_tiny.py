"""
==============================================
Training and evaluating a small ECG classifier
==============================================

This example trains an :class:`~torch_ecg.models.ECG_CRNN` on the CinC
Challenge 2021 sample data with the trainer of the library, reads the learning
curves from the training log, and evaluates the best model on the validation
split.

.. note::

   The sample data holds 50 records, so the run only exercises the workflow.
   The metrics printed and plotted below are not evidence of anything about
   the model; the benchmarks in the repository train the same components on
   the complete databases.

:class:`~torch_ecg.components.trainer.BaseTrainer` implements the training
loop, the optimization schedule, the checkpointing, and the model selection.
A subclass supplies the three task-specific parts: how the data loaders are
built, how one batch is passed through the model, and how a data loader is
evaluated.
"""

# this example trains a network; it runs on its own, not concurrently
# with the other examples
# sphinx_gallery_parallel = False

import contextlib
import io
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator
from torch.utils.data import DataLoader, Dataset

import torch_ecg
from torch_ecg.cfg import DEFAULTS
from torch_ecg.components.outputs import MultiLabelClassificationOutput
from torch_ecg.components.trainer import BaseTrainer
from torch_ecg.databases.datasets import CINC2021Dataset, CINC2021TrainCfg
from torch_ecg.databases.physionet_databases.cinc2021 import compute_metrics
from torch_ecg.model_configs.ecg_crnn import ECG_CRNN_CONFIG
from torch_ecg.models.ecg_crnn import ECG_CRNN
from torch_ecg.utils import seed_everything

matplotlib.use("Agg")  # headless rendering, deterministic on CI

seed_everything(42)


REPO_ROOT = Path(torch_ecg.__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "sample-data" / "cinc2021"

# %%
# The model
# ---------
# ``forward`` of :class:`~torch_ecg.models.ECG_CRNN` returns one vector of
# scores per record.  Turning the scores into predictions is specific to the
# task, hence ``inference`` of the library models is left to a subclass.  For
# a multi-label classifier, the predictions are the sigmoid of the scores
# thresholded at a common value.


class MultiLabelECG_CRNN(ECG_CRNN):
    """ECG_CRNN with the inference of a multi-label classifier."""

    __name__ = "MultiLabelECG_CRNN"

    @torch.no_grad()
    def inference(self, input, class_names=False, bin_pred_thr=0.5):
        input = torch.as_tensor(input, dtype=self.dtype, device=self.device)
        if input.ndim == 2:
            input = input.unsqueeze(0)  # a single record gets a batch dimension
        prob = self.sigmoid(self.forward(input))
        pred = (prob >= bin_pred_thr).int()
        return MultiLabelClassificationOutput(
            classes=self.classes,
            thr=bin_pred_thr,
            prob=prob.cpu().numpy(),
            pred=pred.cpu().numpy(),
        )


# %%
# The trainer
# -----------
# ``run_one_step`` receives ``(signals, labels)`` and returns
# ``(scores, labels)``; the base class applies the loss configured in
# ``train_config.loss`` and runs the backward pass.  ``evaluate`` collects the
# predictions of a whole data loader and scores them with the official metric
# of the challenge, whose ``challenge_metric`` entry is the value the trainer
# monitors to select the best model.
METRIC_NAMES = ["auroc", "auprc", "accuracy", "f_measure", "f_beta_measure", "g_beta_measure", "challenge_metric"]


class MultiLabelTrainer(BaseTrainer):
    """Trainer for multi-label classification datasets."""

    __name__ = "MultiLabelTrainer"

    def _setup_dataloaders(self, train_dataset: Dataset = None, val_dataset: Dataset = None) -> None:
        if train_dataset is None:
            train_dataset = self.dataset_cls(config=self.train_config, training=True, lazy=False)
        if val_dataset is None:
            val_dataset = self.dataset_cls(config=self.train_config, training=False, lazy=False)
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, collate_fn=self.collate_fn)
        self.val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, collate_fn=self.collate_fn)

    @property
    def batch_dim(self) -> int:
        return 0

    @property
    def extra_required_train_config_fields(self):
        return []

    def run_one_step(self, *data):
        signals, labels = data
        return self.model(signals.to(self.device)), labels.to(self.device)

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> dict:
        self.model.eval()
        probs, preds, truths = [], [], []
        for signals, labels in data_loader:
            output = self.model.inference(signals.to(self.device, dtype=self.dtype))
            probs.append(output.prob)
            preds.append(output.pred)
            truths.append(labels.numpy())
        probs, preds, truths = np.concatenate(probs), np.concatenate(preds), np.concatenate(truths)
        metrics = compute_metrics(classes=data_loader.dataset.all_classes, truth=truths, scalar_pred=probs, binary_pred=preds)
        self.model.train()
        return dict(zip(METRIC_NAMES, metrics))


# %%
# Configuration
# -------------
# Everything the run depends on is collected in one configuration, which
# starts from the defaults of the task.  The data directories receive a
# temporary copy of the sample data: the reader and the dataset store derived
# files next to the records.  The log, checkpoint, and model directories are
# set as well, since their defaults lie in the cache directory of the package.
tmp_dir = tempfile.TemporaryDirectory(prefix="torch_ecg-gallery-")
work_dir = Path(tmp_dir.name)
db_dir = work_dir / "cinc2021"
db_dir.mkdir()
for record in SAMPLE_DIR.iterdir():
    if record.suffix in (".hea", ".mat"):
        shutil.copy(record, db_dir / record.name)

train_config = deepcopy(CINC2021TrainCfg)
train_config.db_dir = db_dir
train_config.log_dir = work_dir / "log"
train_config.checkpoints = work_dir / "checkpoints"
train_config.model_dir = work_dir / "saved_models"
train_config.n_leads = len(train_config.leads)  # recorded in the checkpoint

train_config.batch_size = 8
train_config.n_epochs = 4
train_config.log_step = 1  # record the loss of every step in the log
train_config.keep_checkpoint_max = 0  # keep the best model only

# only the csv log is kept: it feeds the learning curves below, and the
# text log would echo the whole configuration and progress to the console
train_config.txt_logger = False
train_config.tensorboardx_logger = False

print(f"device: {DEFAULTS.device}")
print(f"loss: {train_config.loss}, optimizer: {train_config.optimizer}, lr scheduler: {train_config.lr_scheduler}")
print(f"monitored metric: {train_config.monitor}")

# %%
# The model is sized by the classes and the leads of the configuration, and
# its architecture is selected by the names in the model configuration, as
# shown in :doc:`the model example </auto_examples/plot_models>`.
model_config = deepcopy(ECG_CRNN_CONFIG)
model = MultiLabelECG_CRNN(classes=train_config.classes, n_leads=train_config.n_leads, config=model_config)
print(f"backbone: {model_config.cnn.name}, attention: {model_config.attn.name}")
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
print(
    f"output shape for a batch of 2 records of {train_config.siglen} samples: {model.compute_output_shape(train_config.siglen, 2)}"
)

# %%
# Training
# --------
# The trainer builds the data loaders when it is created, and ``train`` runs
# the configured number of epochs, evaluating on the validation split after
# each of them.  The best model is saved whenever the monitored metric
# improves; the returned state dictionary is that of the best model.
# the reader, the dataset, the trainer, and the metric function report
# their progress on the console; the output is discarded here
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    trainer = MultiLabelTrainer(
        model=model,
        dataset_cls=CINC2021Dataset,
        model_config=model_config,
        train_config=train_config,
        device=DEFAULTS.device,
    )
    best_state_dict = trainer.train()

print(f"training set: {trainer.n_train} records, validation set: {trainer.n_val} records")
print(f"best model: epoch {trainer.best_epoch}, {train_config.monitor} = {trainer.best_eval_res[train_config.monitor]:.3f}")
print("metrics of the best model on the validation split:")
for name in METRIC_NAMES:
    print(f"  {name:17s} {trainer.best_eval_res[name]:.3f}")

# %%
# Learning curves
# ---------------
# The csv log written to ``log_dir`` holds one row per logged step: the loss
# of every training step, and the validation metrics of every epoch.
log = pd.read_csv(next(Path(train_config.log_dir).glob("*.csv")))
train_log = log[log["part"] == "train"]
val_log = log[log["part"] == "val"]
steps_per_epoch = int((log["part"] == "train").sum() / train_config.n_epochs)
print(f"{len(train_log)} training steps and {len(val_log)} evaluations logged")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(train_log["step"], train_log["loss"], marker="o", ms=3)
for epoch in range(1, train_config.n_epochs):
    axes[0].axvline(epoch * steps_per_epoch, color="gray", lw=0.6, ls=":")
axes[0].set_xlabel("training step")
axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
axes[0].set_ylabel("loss")
axes[0].set_ylim(bottom=0)
axes[0].set_title("Training loss")

# the monitored metric decides which model is kept; it is drawn thicker
for name in ["auprc", "f_beta_measure", train_config.monitor]:
    axes[1].plot(val_log["epoch"], val_log[name], marker="o", label=name, lw=2.5 if name == train_config.monitor else 1)
axes[1].set_xticks(val_log["epoch"])
axes[1].set_xlabel("epoch")
axes[1].set_ylim(0, 1)
axes[1].set_title("Validation metrics")
axes[1].legend(frameon=False)
fig.tight_layout()

# %%
# Predictions of the best model
# -----------------------------
# The checkpoint stores the weights together with both configurations, so
# :meth:`~torch_ecg.utils.utils_nn.CkptMixin.from_checkpoint` rebuilds the
# model without any further argument.  With ``keep_checkpoint_max = 0`` the
# model directory holds the best model only.
checkpoint = next(Path(train_config.model_dir).iterdir())
print(f"checkpoint: {checkpoint.name}")

best_model, _ = MultiLabelECG_CRNN.from_checkpoint(checkpoint, device=DEFAULTS.device)
best_model.eval()

val_set = trainer.val_loader.dataset
output = best_model.inference(val_set.signals)
print(f"probabilities of shape {output.prob.shape} for {len(val_set)} validation records")

# %%
# The figure lists the predicted probability of every class that occurs in the
# validation split.  A bold value is a prediction (probability not below the
# threshold), and a red frame marks a statement of the reference labels.
present = np.flatnonzero(val_set.labels.sum(axis=0) > 0)
prob = output.prob[:, present]
pred = output.pred[:, present]
truth = val_set.labels[:, present] > 0
class_names = np.array(val_set.all_classes)[present]

fig, ax = plt.subplots(figsize=(9, 6))
image = ax.imshow(prob, vmin=0, vmax=1, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
ax.set_yticks(range(len(val_set.records)), val_set.records)
ax.set_ylabel("validation record")
for row in range(prob.shape[0]):
    for col in range(prob.shape[1]):
        ax.text(
            col,
            row,
            f"{prob[row, col]:.2f}",
            ha="center",
            va="center",
            fontweight="bold" if pred[row, col] else "normal",
            color="white" if prob[row, col] > 0.6 else "black",
        )
        if truth[row, col]:
            ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor="crimson", lw=2))
fig.colorbar(image, ax=ax, label="predicted probability")
fig.tight_layout()

tmp_dir.cleanup()
