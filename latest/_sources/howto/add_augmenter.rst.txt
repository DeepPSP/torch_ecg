.. _howto_add_augmenter:

Add an augmenter
================

Goal
----

To apply a random transform of the signals, during training, that the
package does not ship, without changing the trainer.  The augmenter of
this page sets leads to zero, as happens when an electrode comes off,
so that the model also sees records with missing leads.

What an augmenter is
--------------------

An augmenter is an :class:`~torch_ecg.augmenters.Augmenter`: an
``nn.Module`` whose ``forward`` takes a batch of signals with their
labels and their extra tensors, and returns the same number of tensors.
The trainer builds one :class:`~torch_ecg.augmenters.AugmenterManager`
from the train configuration, and applies it to every batch in its
training loop, before the batch reaches ``run_one_step``.  See
:ref:`concepts/training_internals`.

The augmenter
-------------

The class defines the transform in ``forward``.  The two decorators
register it twice, as the built-in augmenters are: under a name in
snake case, for the train configuration, and under the name of the
class:

.. code-block:: python

    from typing import Any, List, Optional, Sequence, Tuple

    import torch
    from torch import Tensor

    from torch_ecg.augmenters import Augmenter, AugmenterManager
    from torch_ecg.augmenters.registry import AUGMENTERS
    from torch_ecg.cfg import CFG
    from torch_ecg.utils import seed_everything


    @AUGMENTERS.register(name="lead_dropout")
    @AUGMENTERS.register()
    class LeadDropout(Augmenter):
        """Set leads to zero, in a random part of the batch."""

        __name__ = "LeadDropout"

        def __init__(self, prob: float = 0.2, lead_prob: float = 0.5, inplace: bool = True, **kwargs: Any) -> None:
            super().__init__()
            self.prob = prob
            self.lead_prob = lead_prob
            self.inplace = inplace

        def forward(
            self, sig: Tensor, label: Optional[Tensor] = None, *extra_tensors: Sequence[Tensor], **kwargs: Any
        ) -> Tuple[Tensor, ...]:
            batch, n_leads, siglen = sig.shape
            if not self.inplace:
                sig = sig.clone()
            for idx in self.get_indices(prob=self.prob, pop_size=batch):
                leads = self.get_indices(prob=self.lead_prob, pop_size=n_leads)
                sig[idx, leads, :] = 0.0
            return (sig, label, *extra_tensors)

        def extra_repr_keys(self) -> List[str]:
            return ["prob", "lead_prob", "inplace"] + super().extra_repr_keys()


    "lead_dropout" in AUGMENTERS, "LeadDropout" in AUGMENTERS   # (True, True)

``sig`` has the shape ``(batch, lead, siglen)``.  The signals are the
only tensors that the transform changes; the labels and the extra
tensors are returned as they came.  With the largest probabilities the
effect is plain to see:

.. code-block:: python

    seed_everything(42)
    config = CFG(random=False, fs=500, lead_dropout=CFG(prob=1.0, lead_prob=1.0))
    augmenter_manager = AugmenterManager.from_config(config)
    sig = torch.randn(8, 12, 5000)
    label = torch.randint(0, 2, (8, 5), dtype=torch.float32)
    mask = torch.randint(0, 2, (8, 5000, 3), dtype=torch.float32)
    augmented_sig, augmented_label, augmented_mask = augmenter_manager(sig, label, mask)
    tuple(augmented_sig.shape)   # (8, 12, 5000)
    (augmented_sig.abs().sum(dim=-1) == 0).sum().item()   # 91
    torch.equal(augmented_label, label), torch.equal(augmented_mask, mask)   # (True, True)

91 of the 96 leads are all zero; the labels and the mask are those
that went in.

In the train configuration
--------------------------

The manager reads its augmenters from the top level of the train
configuration.  Each key that is a registered name is one augmenter,
and its value is a dictionary of keyword arguments, or ``False`` to
leave the augmenter out.  The two keys that are not augmenters are
``random``, which makes the order of the augmenters random, and
``fs``, which is passed to every augmenter that does not set its own;
the ``**kwargs`` of ``__init__`` above receives it.

.. code-block:: python

    from copy import deepcopy

    from torch_ecg.databases.datasets.cinc2021 import CINC2021TrainCfg

    TrainCfg = deepcopy(CINC2021TrainCfg)
    TrainCfg.lead_dropout = CFG(prob=0.2, lead_prob=0.5)
    [type(aug).__name__ for aug in AugmenterManager.from_config(TrainCfg).augmenters]   # ['Mixup', 'LeadDropout']

Check that the augmenter was picked up.  A key that is not a
registered name is passed over in silence, so a misspelt name, or a
module that was never imported, leaves the training unchanged without
a word:

.. code-block:: python

    misspelt = CFG(random=False, fs=500, lead_droput=CFG(prob=0.2))
    AugmenterManager.from_config(misspelt).augmenters   # ModuleList()

The list is empty.  The trainer keeps its manager as
``augmenter_manager``, so ``trainer.augmenter_manager.augmenters``
answers the same question during a run.

Test
----

The test checks the contract of an augmenter, the shapes and the
tensors that must not change, and that some leads were indeed set to
zero:

.. code-block:: python

    def test_lead_dropout():
        seed_everything(0)
        sig, label, mask = torch.randn(16, 12, 5000), torch.randn(16, 5), torch.randn(16, 5000, 3)
        out_sig, out_label, out_mask = LeadDropout(prob=1.0, lead_prob=1.0)(sig, label, mask)
        assert out_sig.shape == sig.shape
        assert out_label.shape == label.shape
        assert out_mask.shape == mask.shape
        assert (out_sig.abs().sum(dim=-1) == 0).any()  # some leads are all zero
        assert torch.equal(out_label, label) and torch.equal(out_mask, mask)

In a test module, the function follows the definition of the
augmenter, with the first import of the page.

Notes
-----

- ``prob`` is an expected fraction, not a certainty.
  :meth:`~torch_ecg.augmenters.Augmenter.get_indices` draws the number
  of indices from a normal distribution with the mean
  ``prob × pop_size`` and the standard deviation ``0.1 × pop_size``;
  this is why the largest probabilities above left 5 leads of 96
  untouched.
- ``get_indices`` draws from ``DEFAULTS.RNG``, the generator that
  :func:`~torch_ecg.utils.seed_everything` seeds, which makes a run
  with a fixed seed reproducible.  Draw from ``DEFAULTS.RNG`` for what
  it does not cover.
- By default an augmenter modifies the batch in place, and clones the
  signals when ``inplace`` is false; follow the convention.
- A manager holds one instance of a class at most: a second one raises
  ``AssertionError``.
- The augmenters that ship with the package are listed by
  ``AUGMENTERS.list_all()``; the page :ref:`ug_preprocess` shows how they are
  combined.
