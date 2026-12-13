.. _howto_custom_loss:

Train with a custom loss
========================

Goal
----

To optimise a criterion that the package does not ship, without
changing the trainer.  The loss of this page is a binary cross-entropy
that weighs the positive labels higher, so that a missed positive costs
more than a false alarm.

What the trainer does
---------------------

:class:`~torch_ecg.components.trainer.BaseTrainer` builds its criterion
once, by name from the train configuration, and applies it to what
``run_one_step`` of its subclass returns, at every step::

    self.criterion = setup_criterion(train_config.loss, **train_config.get("loss_kw", {}))
    out_tensors = self.run_one_step(*data)
    loss = self.criterion(*out_tensors)

:func:`~torch_ecg.models.loss.setup_criterion` looks the name up in the
``LOSSES`` registry first, and among
the losses of ``torch.nn`` next.  A loss of torch therefore needs no
code, only its name:

.. code-block:: python

    from torch_ecg.models.loss import setup_criterion

    setup_criterion("nn.BCEWithLogitsLoss")   # BCEWithLogitsLoss()

A loss of your own needs three things: a class, its registration, and
two entries of the train configuration.

The loss
--------

A loss is an ``nn.Module`` whose ``forward`` takes the predictions and
the labels and returns the loss as one scalar tensor.  The decorator
registers it in ``LOSSES`` under the name of its class:

.. code-block:: python

    import torch
    import torch.nn as nn

    from torch_ecg.components.registry import LOSSES


    @LOSSES.register()
    class MissedPositiveBCELoss(nn.Module):
        """Binary cross-entropy that weighs the positive labels higher."""

        def __init__(self, pos_weight: float = 3.0, reduction: str = "mean") -> None:
            super().__init__()
            self.pos_weight = pos_weight
            self.reduction = reduction

        def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            weight = torch.where(target > 0.5, self.pos_weight, 1.0).to(input.dtype)
            return nn.functional.binary_cross_entropy_with_logits(
                input, target.to(input.dtype), weight=weight, reduction=self.reduction
            )


    "MissedPositiveBCELoss" in LOSSES   # True
    criterion = setup_criterion("MissedPositiveBCELoss", pos_weight=3.0)
    pred = torch.tensor([[2.0], [-2.0], [0.0]], requires_grad=True)
    label = torch.tensor([[1.0], [1.0], [0.0]])
    loss = criterion(pred, label)
    loss.backward()
    loss.item()   # 2.4849
    setup_criterion("BCEWithLogitsLoss")(pred.detach(), label).item()   # 0.9823

The second record is a positive label predicted to be negative: it
alone makes most of the weighted loss.  The last line is the plain
loss on the same predictions, without the weights.

In the train configuration
--------------------------

The loss is named in ``loss``, and the arguments of its constructor go
in ``loss_kw``:

.. code-block:: python

    from copy import deepcopy

    from torch_ecg.cfg import CFG
    from torch_ecg.databases.datasets.cinc2021 import CINC2021TrainCfg

    TrainCfg = deepcopy(CINC2021TrainCfg)
    TrainCfg.loss = "MissedPositiveBCELoss"
    TrainCfg.loss_kw = CFG(pos_weight=3.0)

Assign ``loss_kw`` as a whole.  :meth:`~torch_ecg.cfg.CFG.update`
merges nested dictionaries key by key, so the keywords of the loss
that the configuration came with would stay next to the new ones:

.. code-block:: python

    dict(CINC2021TrainCfg.loss_kw)   # {'gamma_pos': 0, 'gamma_neg': 0.2, 'implementation': 'deep-psp'}

With ``TrainCfg.update(loss_kw=CFG(pos_weight=3.0))`` these three keys
survive, and the trainer stops before the first step with
``TypeError: MissedPositiveBCELoss.__init__() got an unexpected keyword
argument 'gamma_pos'``.  A loss that accepts ``**kwargs`` would not
stop at all, which is worth knowing before a long run.

Values of ``loss_kw`` that are tensors are moved to the device and the
dtype of the training before the loss is built.

Test
----

The test compares the loss with the weighted mean of its elements,
element by element, and checks that the gradients flow:

.. code-block:: python

    import pytest


    def test_missed_positive_bce_loss():
        criterion = MissedPositiveBCELoss(pos_weight=3.0)
        pred = torch.tensor([[2.0], [-2.0], [0.0]], requires_grad=True)
        label = torch.tensor([[1.0], [1.0], [0.0]])
        loss = criterion(pred, label)
        element = torch.nn.functional.binary_cross_entropy_with_logits(pred.detach(), label, reduction="none")
        expected = (element * torch.tensor([[3.0], [3.0], [1.0]])).mean()
        assert loss.item() == pytest.approx(expected.item())
        loss.backward()
        assert pred.grad is not None

In a test module, the function follows the definition of the loss.

Notes
-----

- ``forward`` takes the tensors that ``run_one_step`` returns, in
  their order: the predictions and the labels, and a mask of weights
  for a loss that consumes one, as
  :class:`~torch_ecg.models.loss.MaskedBCEWithLogitsLoss` does.
- To register a class under another name, pass it:
  ``@LOSSES.register(name="missed_positive")``.  A name that is taken
  raises ``KeyError``, unless ``override=True`` is passed.
- The losses that ship with the package are
  ``WeightedBCELoss``, ``BCEWithLogitsWithClassWeightLoss``,
  ``MaskedBCEWithLogitsLoss``, ``FocalLoss`` and ``AsymmetricLoss``;
  ``LOSSES.list_all()`` has the current list.
- The page :ref:`concepts/config_system` explains the roles of the
  three layers of configuration and of ``CFG``; for the trainer, see
  :ref:`ug_training` and :ref:`concepts/training_internals`.
