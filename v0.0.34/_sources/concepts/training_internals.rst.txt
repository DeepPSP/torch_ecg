.. _concepts/training_internals:

Inside the trainer
==================

:class:`~torch_ecg.components.BaseTrainer` provides the training loop
every benchmark builds on. This page describes that loop, together
with its determinism machinery.

Anatomy of the training loop
----------------------------

``BaseTrainer`` subclasses implement ``_setup_dataloaders``,
``run_one_step`` and ``evaluate``; the base class implements the loop. Per
training step::

    out_tensors = self.run_one_step(*data)   # (preds, labels), no loss
    loss = self.criterion(*out_tensors)      # applied by the base loop

The criterion is **assembled by name** from ``train_config.loss``
through the ``LOSSES`` registry (as are the optimizer and scheduler
from their config entries), so a benchmark switches losses by editing
a single config field, without code changes. An optional ``flooding_level`` wraps the
loss with the flooding regularizer before ``backward()``.

After each epoch, the trainer validates and then applies the
following decision logic:

- If ``train_config.monitor`` is set (an evaluation-metric name, e.g.
  ``"challenge_metric"``), a new best value promotes the just-saved
  checkpoint to *best model*; ``early_stopping`` (with ``patience``
  and ``min_delta``) can stop the run when no improvement accumulates
  for enough epochs.
- ``keep_checkpoint_max`` bounds how many per-epoch checkpoints stay
  on disk — the oldest are removed beyond the limit.
- If no monitor is set, the **last** model is kept as the best (the
  trainer logs this explicitly).

Resuming a training that was interrupted is not supported at the
moment: ``resume_from_checkpoint`` raises ``NotImplementedError``.  A
checkpoint keeps the weights and the configuration of the model, and
not the state of the optimizer, of the scheduler or of the random
generators; it serves to rebuild the model, with ``from_checkpoint``.

Determinism: seeding and workers
--------------------------------

:func:`~torch_ecg.utils.seed_everything` seeds **all** generators the
package and its dependencies draw from:

- ``DEFAULTS.RNG`` — the package's canonical
  :class:`numpy.random.Generator` (recreated fresh),
- the global ``random`` and ``numpy.random`` states (third-party code
  draws from them),
- torch's CPU and CUDA generators.

With ``num_workers > 0`` there is a second, subtler issue.
PyTorch reseeds *its own* generators in every DataLoader worker
(``base_seed + worker_id``), but it knows nothing about user-held
:class:`numpy.random.Generator` instances. Under ``fork`` (the Linux
default), every worker inherits a **copy** of the parent's
``DEFAULTS.RNG``, so all workers would run identical augmentation
streams — the same "random" noise in every worker.
:func:`~torch_ecg.utils.worker_init_fn` derives a distinct,
reproducible seed from the worker-specific ``torch.initial_seed()``
and reseeds ``DEFAULTS.RNG`` per worker. Together the two functions
give bit-wise reproducible runs:

.. code-block:: python

   import torch
   from torch.utils.data import DataLoader, TensorDataset
   from torch_ecg.utils import seed_everything, worker_init_fn

   seed_everything(42)
   ds = TensorDataset(torch.randn(100, 12, 5000))
   dl = DataLoader(ds, batch_size=32, num_workers=4,
                   worker_init_fn=worker_init_fn)

Where augmentation happens
--------------------------

The augmenters of :mod:`torch_ecg.augmenters` run online, in the
**training process**: the trainer builds one
:class:`~torch_ecg.augmenters.AugmenterManager` from the train
configuration and applies it to every batch in its training loop,
before the batch reaches ``run_one_step``::

    data = self.augmenter_manager(*data)   # signals, labels, *extra tensors
    out_tensors = self.run_one_step(*data)

The data loaders deliver the batches as the datasets made them, and an
augmenter sees whole batches.  The augmenters are named by the keys of
the train configuration; the page :ref:`howto_add_augmenter` shows the
conventions and the way to add one.

A dataset can add augmented segments of its own while it slices the
records, as the dataset of CPSC 2021 does with stretch-compressed
segments; that is a preparation of the data, done once, and not the
manager of the trainer.
