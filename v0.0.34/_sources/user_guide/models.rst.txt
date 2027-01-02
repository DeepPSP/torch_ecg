.. _ug_models:

Models and configurations
=========================

Task models
-----------

The task-level models take the class list, the number of leads, and a
config:

.. code-block:: python

    from torch_ecg.models import ECG_CRNN
    from torch_ecg.model_configs import ECG_CRNN_CONFIG

    from copy import deepcopy

    config = deepcopy(ECG_CRNN_CONFIG)
    config.cnn.name = "resnet_nature_comm_bottle_neck_se"
    classes = ["NORM", "AF", "MI"]
    model = ECG_CRNN(classes=classes, n_leads=12, config=config)

    import torch
    sig = torch.randn(2, 12, 4000)        # (batch, n_leads, n_samples)
    out = model(sig)                      # (2, 3), one score per class
    model.compute_output_shape(4000, 2)   # (2, 3) -- computable without
                                          # a forward pass

The full catalogue of task models (classification, sequence labeling,
U-Net segmentation, RR-LSTM, ...) is in :mod:`torch_ecg.models`; each
supports ``compute_output_shape`` so that architectures can be composed
and checked statically.

Building blocks
---------------

Models are assembled from registered backbones and blocks; the ready
made block configs are catalogued in :mod:`torch_ecg.model_configs`
(VGG / ResNet families / TResNet / DenseNet / Xception / MobileNet /
MultiScopic CNN / attention modules / RNN / MLP heads).  Custom backbones
are registered through the same registries:

.. code-block:: python

    import torch.nn as nn
    from torch_ecg.models import BACKBONES

    @BACKBONES.register()
    class MyBackbone(nn.Module):
        ...

    my_config = deepcopy(config)
    my_config.cnn.name = "MyBackbone"   # then usable by name in any config

Checkpoints
-----------

Checkpoints written via
:meth:`~torch_ecg.utils.CkptMixin.save` carry the **full**
model config, so a trained model can be reloaded with a single call,
on any machine:

.. code-block:: python

    from torch_ecg.cfg import CFG

    # the configuration the model was trained with, a `CFG` (see the Training page)
    train_config = CFG(classes=classes, n_leads=12, fs=500)
    ckpt = model.save("ckpt", train_config=train_config, model_config=config)
    # `ckpt` is a single `.safetensors` file, or a directory with the
    # weights and the two configs if `safetensors_single_file=False`

    from torch_ecg.models import ECG_CRNN
    model, train_config = ECG_CRNN.from_checkpoint(ckpt)
    out = model(sig)     # the forward pass, as before the model was saved

``train_config`` is the configuration the model was trained with, from
which the preprocessing steps are read.  Turning ``out`` into
predictions (the R peaks of a record, its diagnoses, ...) is task
specific: :meth:`~torch_ecg.models.ECG_CRNN.inference` raises
``NotImplementedError``, and a model of one's own gives it, as the
benchmarks do, for example ``benchmarks/train_unet_ludb/model.py``.

Remote (pre-trained) checkpoints work the same way via
``from_remote(url, model_dir)``.  See the ``test_seq_lab_net`` /
``test_mixin_classes`` tests for round-trips of all three on-disk
formats (single-file safetensors, directory, ``.pth``).
