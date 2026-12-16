.. _concepts/glossary:

Glossary
========

The words that the documentation uses with a meaning of their own:
those of the domain, and those of the package.

.. glossary::

   annotation
      The labels stored with a record: the positions of the beats, the
      rhythms, the diagnoses, and so on, depending on the database.  A
      :term:`reader` loads them with ``load_ann``.

   attention block
      A module of a :term:`task model` placed between its backbone and
      its head, named in the ``attn`` entry of the
      :term:`model configuration` and taken from the ``ATTN_LAYERS``
      registry, as ``SE`` and ``Transformer`` are.

   augmenter
      A random transform applied to a batch of signals during training,
      together with their labels, to widen the variety of the training
      data: baseline wander, random masking, mixup, and so on.  The
      :term:`trainer` keeps them in one ``AugmenterManager`` and applies
      it to every batch.  The page :ref:`howto_add_augmenter` shows how to add
      one.

   backbone
      The network of a :term:`task model` that extracts features from
      the signal, named in the ``cnn`` entry of the
      :term:`model configuration` and taken from the ``BACKBONES``
      registry.

   benchmark
      A training script under ``benchmarks/`` that reproduces the entry
      of the package into one of the contests.  They are the reference
      for how the pieces are put together; several of them run in the
      :ref:`gallery <examples>`.

   checkpoint
      The weights of a model together with its
      :term:`model configuration`, in the ``safetensors`` format and
      written by ``CkptMixin.save``; ``CkptMixin.from_checkpoint``
      rebuilds the model from it.  The state of the optimizer is not
      part of it.

   CFG
      :class:`~torch_ecg.cfg.CFG`, the dictionary that carries every
      configuration of the package and mirrors each of its entries as
      an attribute, so that ``config.key`` and ``config["key"]`` are
      the same thing.  Its :meth:`~torch_ecg.cfg.CFG.update` merges
      nested dictionaries.  See :ref:`concepts/config_system`.

   criterion
      Another name for the :term:`loss`.

   DEFAULTS
      :data:`~torch_ecg.cfg.DEFAULTS`, the object that holds the
      settings of the whole package: the data
      type (``DTYPE``, ``np_dtype``, ``dtype``), the seed and the random
      generator (``SEED``, ``RNG``), the directories of logs,
      checkpoints, models and work, and the device.  See
      :ref:`concepts/config_system`.

   database
      A collection of ECG records with their annotations, as PhysioNet
      distributes them, or one of your own.  In the package the word
      also covers its :term:`reader`.

   dataset
      A ``torch.utils.data.Dataset`` that turns the records of a
      :term:`database` into the tensors a model is trained on:
      :term:`segments <segment>` of a fixed length, with the leads
      selected and the signals preprocessed, each with its
      :term:`label`.  The datasets of the package take a
      :term:`train configuration` and a :term:`reader`.

   generalized interval
      A list of :term:`intervals <interval>`, for a span that consists
      of several parts, as all the QRS complexes of a record do.  See
      :ref:`concepts/representations`.

   head
      The last part of a :term:`task model`, after the backbone and the
      attention block, which turns the features into the outputs of the
      task; for a classification, pooling over time followed by a
      linear layer.  In the :term:`model configuration` of
      :class:`~torch_ecg.models.ECG_CRNN` it is the ``clf`` entry.

   interval
      A pair ``[a, b]`` of indices of samples.  See
      :ref:`concepts/representations`.

   label
      What a model is trained to predict.  For a classification, a
      vector of ones and zeros over the classes of the task, with a one
      for each class that holds.  For the delineation of waves, a
      :term:`waveform mask`.

   lead
      One channel of an ECG: the voltage between two electrodes, named
      ``I``, ``II``, ``III``, ``aVR``, ``aVL``, ``aVF`` or ``V1`` to
      ``V6`` in the standard of twelve leads.  A signal has one row per
      lead.

   lead-first
      The layout of a signal in which the lead is the first axis: an
      array of the shape ``(n_leads, n_samples)``.  It is the default
      of the package; the other layout is called ``lead_last``.  See
      :ref:`concepts/representations`.

   loss
      The function that measures how far the predictions are from the
      labels; its value is what training minimises.  The
      :term:`trainer` builds it by name from the
      :term:`train configuration`, with ``loss`` and ``loss_kw``,
      through the ``LOSSES`` registry.  Also called the
      :term:`criterion`.  The page :ref:`howto_custom_loss` shows how to add
      one.

   model configuration
      The :term:`CFG` that describes a :term:`task model`: its
      backbone, its attention block and its head with their parameters,
      together with the fields of the task such as ``classes`` and
      ``n_leads``.  A :term:`checkpoint` keeps it.  See
      :ref:`concepts/config_system`.

   monitor
      The entry of the :term:`train configuration` that names the
      metric of the validation set by which the best model is chosen; a
      larger value is the better one.  Without it the model of the last
      epoch is kept.

   preprocessor
      A transform that a :term:`dataset` applies to every signal in the
      same way, before it becomes a segment: removing the baseline,
      filtering, normalising.  The datasets compose them with a
      ``PreprocManager``; the classes are in the ``PREPROCESSORS``
      registry.

   R-peak
      The peak of the QRS complex; its position is taken as the
      position of the beat.

   reader
      A class derived from :class:`~torch_ecg.databases.base._DataBase`
      or from
      :class:`~torch_ecg.databases.PhysioNetDataBase` that lists the
      records of a :term:`database` and loads their signals and
      annotations.  The page :ref:`ug_data` shows the ones of the package,
      and the page :ref:`howto_add_database_reader` how to add one.

   record
      One recording of a :term:`database`, with a name.  The unit that
      a :term:`reader` lists, in ``all_records``, and loads, with
      ``load_data`` and ``load_ann``.

   registry
      A table from names to classes, so that a configuration can name a
      class and the code finds it: ``MODELS``, ``BACKBONES``,
      ``ATTN_LAYERS``, ``LOSSES``, ``OPTIMIZERS``, ``SCHEDULERS``,
      ``PREPROCESSORS``, ``AUGMENTERS``.  ``build(name, **kwargs)``
      creates an instance.  See :ref:`concepts/architecture`.

   sampling frequency
      The number of samples of a signal in one second, in Hz.  A reader
      exposes it as ``fs``; at 500 Hz, ten seconds make 5000 samples.

   segment
      A number of consecutive samples of a record, of the
      :term:`signal length` a model takes: the unit that a model
      receives.  Datasets cut the records into segments.

   sequence tagging
      A task in which every sample of the signal gets a label, rather
      than the whole record; the delineation of the waves is one.  The
      model returns a
      :class:`~torch_ecg.components.outputs.SequenceTaggingOutput`.

   signal length
      The number of samples of a :term:`segment`, along the axis of
      time; the entry ``siglen`` of the :term:`train configuration`.

   subject
      The person a record was taken from.  Records of one subject
      resemble each other more than records of different subjects do.

   task model
      A model in the ``MODELS`` registry that owns the inputs and the
      outputs of a task (the leads, the signal length, the classes) and
      combines a backbone, an attention block and a head:
      :class:`~torch_ecg.models.ECG_CRNN`,
      :class:`~torch_ecg.models.ECG_SEQ_LAB_NET`,
      :class:`~torch_ecg.models.ECG_UNET`.

   train configuration
      The :term:`CFG` that says how a model is trained: the optimizer,
      the scheduler, the loss, the augmenters, the batch size, the
      number of epochs, the monitored metric.  It belongs to the
      :term:`trainer`; the benchmarks call it ``TrainCfg``.

   trainer
      :class:`~torch_ecg.components.trainer.BaseTrainer`: the loop that
      trains a model, one step per batch and one validation per epoch,
      with its checkpoints and its early stopping.  A subclass provides
      the data loaders, ``run_one_step`` and ``evaluate``.  See
      :ref:`concepts/training_internals`.

   tranche
      A named part of the records of the CinC 2021 database, named by a
      letter, as ``A`` or ``E``; ``tranches_for_training`` in its
      :term:`train configuration` says which ones are used.

   waveform mask
      An integer array with the shape of the signal in which the value
      of each sample names the wave it belongs to, zero for none, with
      a ``class_map`` that pairs the names and the values.  See
      :ref:`concepts/representations`.

   working directory
      The directory in which a :term:`reader` or a :term:`trainer`
      keeps its intermediate files.  A reader takes ``working_dir``
      when it is created and puts a folder named after the database
      inside; by default it lies under ``DEFAULTS.working_dir``, in the
      cache of the package.
