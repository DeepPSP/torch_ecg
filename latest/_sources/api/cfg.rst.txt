.. _cfg:

Configuration
=============

The class of every configuration of the package, and the settings that
hold for the whole package.  The page :ref:`concepts/config_system`
explains how they are used.

.. autoclass:: torch_ecg.cfg.CFG
   :members:

.. autoclass:: torch_ecg.cfg.DTYPE
   :members:

.. py:data:: torch_ecg.cfg.DEFAULTS

   Settings that hold for the whole package:

   - the data type: ``DTYPE``, ``str_dtype``, ``np_dtype`` and
     ``dtype``;
   - the seed and the random generator: ``SEED``, ``RNG``,
     ``RNG_sample`` and ``RNG_randint``;
   - the directories of the logs, the checkpoints, the saved models
     and the working files: ``log_dir``, ``checkpoints``,
     ``model_dir`` and ``working_dir``;
   - ``prefix``, the prefix of the names of the loggers, and ``eps``,
     a small number that keeps divisions away from zero;
   - ``device``, the device PyTorch runs on, found at the first
     access;
   - ``set_seed`` and ``change_dtype``, documented below.

.. autofunction:: torch_ecg.cfg.DEFAULTS.change_dtype

.. autofunction:: torch_ecg.cfg.DEFAULTS.set_seed
