Changelog
=========

All notable changes to this project will be documented in this file.

The format is based on `Keep a
Changelog <https://keepachangelog.com/en/1.1.0/>`__, and this project
adheres to `Semantic
Versioning <https://semver.org/spec/v2.0.0.html>`__.

`Unreleased <https://github.com/DeepPSP/torch_ecg/compare/v0.0.33...HEAD>`__
----------------------------------------------------------------------------

Added
~~~~~

- ``Transformer`` takes ``norm_first``, the place of the layer
  normalization: after each residual addition by default (post-LN),
  which trains steadily with a learning rate warm-up, or before the
  attention and the feed-forward layer, with a final layer normalization
  (pre-LN), which trains without one.
- Add a pure-Python ``boto3`` downloader for ``s3://`` URLs, used by
  ``http_get`` when the AWS CLI is not installed.
- Add a user guide (reading databases, preprocessing and augmentation,
  models, training, evaluation) and a concepts section (data
  representation, the configuration system, the trainer, model
  assembly) to the documentation, and write the tutorial.
- Add three how-to guides (a custom loss, an augmenter, and a reader
  for a database of one's own) and a glossary to the documentation.
- Add an executable examples gallery (sphinx-gallery) to the
  documentation: reading and plotting ECG records, preprocessing,
  augmentation, datasets, models, and a small training run, executed on
  the bundled sample data at documentation build time.
- Add versioned documentation: the site builds ``latest`` and every
  release listed in ``docs/versions.yaml`` (from 0.0.33 on), with a
  version switcher in the pages and a banner on the pages that are not
  of the latest release; the pages keep their addresses of the previous
  layout (``<page>.html`` at the root of the site) as redirects to
  ``latest/``, and the addresses that resolve to nothing get a page of
  their own.
- ``CINC2018.plot_ann`` plots the arousals: a band across the hypnogram
  for each of them, coloured by its type, with a legend.
- Add ``CFG.todict()``, the config as a plain ``dict``, the nested
  configs included; a library that takes plain data, ``yaml.safe_dump``
  for one, accepts it and refuses a ``CFG``.

Changed
~~~~~~~

- ``MITDB.load_ann`` and ``load_rhythm_ann`` number the rhythm types of
  a mask by the ``rhythm_types`` they are given, instead of by
  ``rhythm_types`` of the reader; with the default ``rhythm_types``
  the mask is unchanged. The RR sequences of the ``rr_lstm`` task of
  ``MITDBDataset`` follow suit: those computed before have to be
  computed again (``force_recompute=True``).
- Rewrite all eight contest examples under ``benchmarks/`` on the
  modern ``torch_ecg`` APIs, runnable as
  ``python -m benchmarks.train_*.train`` with a ``--smoke`` debug
  mode; ``test/test_pipelines`` becomes thin wrappers over them.
- Drop support for Python 3.10 (end-of-life since 2026-10):
  ``requires-python >= 3.11``, and the CI matrix becomes
  ``3.11 / 3.12 / 3.13 / 3.14 / 3.15``.
- Remove the upper bound on ``pandas`` (``pandas >= 2.2.2``).
- ``import torch_ecg`` no longer imports ``biosppy`` and
  ``matplotlib``: the biosppy-based R-peak detectors,
  ``filter_signal`` and the ``ecg_plot`` plotting stack import them at
  first use.
- Import-time side effects removed (import purity): the AHA aux-data
  module no longer leaves ``future.no_silent_downcasting`` flipped in
  the process-global pandas options (saved and restored around the
  table parsing); ``DEFAULTS.device`` is detected lazily on first
  access instead of probing the CUDA driver at import (matters for
  Python 3.14+ multiprocessing workers, which re-import the package,
  and freezes the device before ``CUDA_VISIBLE_DEVICES`` can be set);
  the ``TrainCfg`` modules of the 6 datasets no longer create their
  log/checkpoint/model directories at import -- every consumer
  (trainer, loggers, ``CkptMixin.save``, ``http_get``) creates them on
  demand.
- CI: the documentation job builds on Python 3.14, and the
  ``test-ppl``, ``test-models`` and ``test-databases`` workflows are
  retired in favor of the ``run-pytest`` lanes.
- GitHub releases take the matching changelog section as the body of
  the release notes, with GitHub's "What's Changed" list appended.
- GitHub releases now carry the **sdist** as an asset (numpy-style: source
  on GitHub, wheels stay on PyPI); previously releases attached no files.
- The legacy-checkpoint test asset of ``test_seq_lab_net`` moved from
  Google Drive to this repository's release assets (``test-assets-v1``):
  gdrive quota errors made the test flaky (``gdown`` failures escape
  as-is instead of the expected ``RuntimeError``).

Deprecated
~~~~~~~~~~

- ``AttentionWithContext``: it does not attend over the time steps (the
  sum runs over the channels, ``mask`` is ignored, and the normalized
  weights are not used). Use ``AttentivePooling`` instead. The class
  raises a ``DeprecationWarning``, and will be removed in a future
  release.

Removed
~~~~~~~

- Remove ``torch_ecg.utils.rdheader``, a copy of ``wfdb.rdheader`` that
  followed the private parsers of wfdb by hand and broke with wfdb 6.2;
  call ``wfdb.rdheader`` instead, which takes a ``pathlib.Path`` as
  well, with the name of the record without the ``.hea`` suffix.
- Remove ``ECG_YOLO_CONFIG``: the package has no detection model, so
  nothing could build it.
- Remove the settings of the shipped model configs that no model read:
  the copies, at the top level of the backbones, of settings the
  backbones take from their blocks (``kernel_initializer``, ``bias``,
  ``activation``, ``kw_activation``, ``increase_channels_method``,
  ``ordering``, ``depth_multiplier``, ``groups``, ``expansion``), the
  ``dilation`` of the VGG blocks, which have none, the ``num_skip`` and
  ``increase_channels_at`` of the Stanford blocks, which no model read
  either, and the ``global_pool_size`` of the CRF head, which has no
  global pooling. The models are unchanged.
- Remove ``FeatureExtractor`` and ``ModelOutputs`` from
  ``torch_ecg.models.grad_cam``: they served the way ``GradCam`` used to
  run the modules of a model, nothing in the package used them, and
  ``__all__`` did not list them.

Fixed
~~~~~

- ``torch_ecg.utils.utils_signal.normalize`` now promotes integer (and
  boolean) inputs to a floating-point dtype before computing statistics
  and returning the result, avoiding integer overflow in ``min-max``
  scaling, integer truncation of fractional ``mean``/``std`` values, and
  truncation of the normalized output back to integers (floating-point
  inputs keep their dtype).
- ``ECG_CRNN`` and ``ECG_CRNN_v1`` build the attention that
  ``config.attn.name`` names, under whichever of its registered names,
  and read its settings under that name or under another name of the
  same attention. With the default config, 15 of the 20 registered names
  raised ``KeyError``, as the config gives no settings under them; with
  the settings copied under each name, ``cbam`` and ``attentive_pooling``
  were among the nine that still raised, and so was an attention of
  one's own. A name that names no registered attention built the
  attention whose name it contains, and raises ``NotImplementedError``
  now, with the nearest registered name if it is a misspelling.
  ``attentive_pooling`` pools over the time steps, so it is followed by
  no global pooling, with a warning if the config asks for one.
- ``ECG_CRNN_v1.compute_output_shape`` gives the shape of the output,
  which it did not with ``self_attention`` or ``transformer`` and no
  global pooling, nor with ``rnn.name = "linear"``, nor with
  ``rnn.lstm.retseq`` False.
- ``Transformer`` raises ``ValueError`` for a number of heads that is
  not from 1 to ``input_size``: 0 gave ``ZeroDivisionError``, and a
  greater number an assertion of PyTorch that did not say why. A keyword
  argument that it does not read raises ``RuntimeWarning``, where it
  used to be passed over in silence.
- ``normalize`` of ``torch_ecg.utils.utils_signal_t``, the one for
  tensors, converts an integer or boolean tensor to a floating-point
  dtype first, ``torch.float32`` or, for the dtypes of 32 and 64 bits,
  ``torch.float64``, and gives a new tensor whatever ``inplace`` says.
  Such a tensor raised ``RuntimeError`` or ``NotImplementedError``, as
  did the ``Normalize`` preprocessor of ``torch_ecg.preprocessors``.
- ``normalize`` of ``torch_ecg.utils.utils_signal_t`` takes a scalar
  tensor for `mean` and for `std`, as its docstring says. Such a tensor
  raised ``ValueError`` about the shape.
- ``GradCam`` never returned a map, and raised on the models of this
  package: it indexed the activation of the target layer as if it had
  two spatial dimensions, and ran the top-level modules of the model
  one after the other. It returns the map of a class now, for a batch
  and for several target layers, as pytorch-grad-cam computes it: cut
  at 0, scaled to run from 0 to 1 and resampled to the length of the
  signal. The model is run by its own ``forward``, and a model that
  labels the signal is read too. The map is resampled by linear
  interpolation, where the reference implementation uses a spline.
- ``AugmenterManager.from_config`` and ``PreprocManager.from_config``,
  in ``torch_ecg.preprocessors`` as in ``torch_ecg._preprocessors``,
  raise ``RuntimeWarning`` for a key that is a misspelling of the name
  of a registered augmenter or preprocessor, and name the name it is
  closest to: such a key is one character away from a name, or the
  same name in another case or with other underscores. It used to be
  passed over in silence, which left the augmenter or the preprocessor
  out of the training. The other keys are passed over as before, for
  the configuration can be the whole training configuration.
- The same three methods read the other values of a key that names an
  augmenter or a preprocessor the same way: ``False`` or ``None``
  leaves it out, ``True`` gives it its default settings, and any other
  value raises ``TypeError``, naming the key and its value.
  ``AugmenterManager.from_config`` and ``PreprocManager.from_config``
  in ``torch_ecg.preprocessors`` used to take ``None`` for ``True``,
  which raised on the ``bandpass = None`` of the training
  configurations of CINC2020 and CINC2021, and used to give the default
  settings for a number or a string without a word. In
  ``torch_ecg._preprocessors``, ``True`` used to build no preprocessor.
- ``SHHS.get_subject_id`` drops a check of the visit of the record
  that never raised: the number of the visit is an ``int``, and was
  compared with a string. The id of a record of the second visit is
  made as before, from the visit and the nsrrid, as its docstring
  says.
- The challenge score of ``CPSC2021`` takes an episode of AF that
  lasts to the end of the record: ``ue_calculate`` raised
  ``IndexError`` for an endpoint at ``len_sig``, where the reference
  annotations end such an episode, and ``score`` took the record for a
  paroxysmal AF instead of a persistent one. This differs from the
  official scoring code, as the docstrings of the two functions say.
- ``CPSC2021`` and ``CINC2021`` read the stats and the list of the
  records of each diagnosis that they keep in the folder of the
  database as they were, whatever records the folder had: a record
  added later was missing from them, and a record taken out stayed in
  them. Both are made again when their records are not the records of
  the folder. ``CPSC2021`` lists the records in one order, by subject
  then by record, where the list had two. A ``CINC2021`` reader built
  with ``subsample`` no longer keeps its own stats and list, which
  cover the subsample alone, in the folder.
- ``RefInfo`` of ``CPSC2021`` raises ``ValueError``, naming the
  record, for a record whose header names none of the classes of the
  challenge; the official scoring code returns ``-1`` there, and the
  caller fails with ``TypeError``.
- A ``CPSC2019`` reader built with ``subsample`` no longer writes the
  records of its subsample into ``records.json``, which lists the
  records of the folder.
- ``CPSC2018.get_subject_info`` ignored its ``items`` argument and
  always returned age and sex; it now returns the requested items, and
  leaves out the ones it does not have.
- The ``af_event`` task of ``MITDBDataset`` took AFL for AFIB: the
  stored rhythm mask numbers the rhythm classes of its config, while
  the dataset binarized the mask with the numbers of the database
  reader.
- ``BidirectionalLSTM`` and ``StackedLSTM`` return the final hidden
  state of each direction of the last layer when
  ``return_sequences`` is False. For a bidirectional LSTM, the
  backward half of the output was the state after the last time step
  only; the output of a unidirectional LSTM is unchanged. A model with
  a bidirectional LSTM and ``retseq=False`` trained before
  (``ATI_CNN_CONFIG`` is one) gives other outputs now, and has to be
  trained again. A ``PackedSequence`` input is accepted now, instead
  of raising ``TypeError`` with ``return_sequences`` False, or with
  dropout between the layers of ``StackedLSTM``, and ``StackedLSTM``
  raises ``ValueError`` for an empty ``hidden_sizes``.
- ``CRF`` decodes a batch of sequences of different lengths: with a
  ``mask`` that ends them at different time steps, the decoder raised
  ``ValueError``. The time steps after the end of a sequence are all
  zero in its output.
- ``ATI_CNN_CONFIG`` sets the dropout between its LSTM layers under
  ``rnn.lstm.dropouts``, the key the models read; ``rnn.lstm.dropout``
  was read by nothing. The value is the same, so the model is the same.
- ``len`` of a database reader lists the records when they were not
  listed yet, instead of returning 0.
- Follow the CPSC challenge websites to their new addresses
  (``https://www.pastconf.com/icbeb/``) in the readers and the
  READMEs. ``CPSC2018`` downloads its labels from there; the
  archives of its training set are still missing at the links of
  the website.
- Fix NaN gradients of ``AsymmetricLoss`` with ``gamma_neg`` or
  ``gamma_pos`` below 1: the focusing factor and its gradient are 0
  where their base is 0 (a negative label with ``p <= prob_margin``,
  a positive label with ``p == 1``), where the term of the loss
  vanishes anyway.
- Fix ``AsymmetricLoss`` with ``implementation="deep-psp"``: the
  focusing factor of the negative term used the unshifted probability
  instead of ``max(p - prob_margin, 0)``, and with
  ``disable_torch_grad_focal_loss=True`` the focal weights were
  missing from the gradients.
- ``import torch_ecg`` no longer fails when no home directory can be
  determined (``HOME`` unset for a UID without a ``/etc/passwd``
  entry, as in minimal container images or on HPC nodes). The cache
  directory is resolved from ``TORCH_ECG_CACHE_DIR``,
  ``XDG_CACHE_HOME``, ``~/.cache``, or a private temporary directory,
  with one ``RuntimeWarning`` when a fallback directory is selected.
- Fix ``CkptMixin.save`` storing only the model's inner config (a
  regression in 0.0.32), which broke ``from_checkpoint`` for models
  whose ``__init__`` reads the outer config (e.g. ``config.classes``):
  it takes a ``model_config`` parameter, and
  ``BaseTrainer.save_checkpoint`` passes the trainer's ``model_config``.
- ``make_safe_globals`` emits a ``RuntimeWarning`` listing the config
  fields it drops, which used to vanish silently.
- Fix the ``append`` and ``prepend`` modes of ``add_docstring``: the
  two parts could end up with different indentation, depending on
  the Python version and on whether a part is a plain string or the
  ``__doc__`` of another object, so that ``sphinx.ext.napoleon`` did
  not recognise the sections of the joined docstrings.
- Work around a ``TypeError`` of ``Annotation.get_contained_labels``
  in wfdb 4.3.1 and older under pandas >= 3, which broke
  ``rdann(..., summarize_labels=True)`` on the annotation objects
  returned by the readers.
- ``PhysioNetDataBase.version`` infers the latest version from the
  ``s3://physionet-open`` bucket layout, and no longer falls back to
  "1.0.0" when the PhysioNet website is unreachable (an outdated
  version can have a file layout the reader cannot parse).
- The ``url_`` HEAD probe of the static zip URL has a timeout and
  falls back to the ``get-zip`` endpoint on request errors (it used
  to hang for minutes).
- cinc2021 ``_aggregate_stats``: fix ``KeyError: 'diagnosis'`` when no
  cached stats file exists.
- cpsc2020 ``compute_metrics``: fix the per-record counters printed
  uninitialized in verbose mode.
- Add the PhysioNet/CinC Challenge databases to the bundled list of
  PhysioNet databases, so that the readers ``CINC2017``, ``CINC2018``,
  ``CINC2020`` and ``CINC2021`` no longer log a missing database and
  their ``url_`` resolves.
- ``SequenceTaggingOutput.__name__`` is no longer overwritten by the
  ``SequenceLabellingOutput`` alias.
- Remove the deprecation warnings raised at import time and when
  building the shipped model configurations (``inplace=True`` calls in
  the database readers, ``@torch.jit.script`` on ``_GroupFC``, an
  ``.at`` enlargement in the CPSC2018 reader, and deprecated keywords
  passed by the ``mobilenet_v1`` backbone, ``MultiConv`` and
  ``ECG_CRNN``); the built models are unchanged.
- Fix a second race in the one-time ``database_citation.csv`` migration
  (the first one, the ``unlink`` race, was fixed in 0.0.33): when several
  processes import the package concurrently, one could ``read_csv`` the
  citation cache while a sibling was still writing it, crashing at import
  with a parse error (observed on the ubuntu-24.04 CI canary). The cache
  is now written atomically (temp file + ``os.replace``) and a partially
  written cache is treated as empty instead of raising.
- The atomic-rename temp file of that same migration now carries the
  process id in its name: with a single shared name, a concurrent
  importer's ``os.replace`` consumed the temp file and the remaining
  importers' replaces failed with ``FileNotFoundError`` (3/6 concurrent
  importers crashed in the nightly full suite).
- ``benchmarks/train_crnn_cinc2023``: under pandas 3, the flags of the
  auxiliary signals (``ECG``, ``REF``, ``OTHER``) of the record table
  stayed missing instead of turning into ``False``, since an in-place
  method on a column no longer updates the table it was taken from;
  the filled column is assigned.
- ``SelfAttention`` no longer raises ``KeyError`` when ``kdim`` or
  ``vdim`` is given and differs from ``embed_dim``: the value is
  replaced by ``embed_dim`` with a ``RuntimeWarning``, as the warning
  says.
- ``DownSample``: ``padding`` pads the input of the ``"lp"`` mode, as
  it does for the other modes (it used to be added after the pooling,
  so that ``compute_output_shape`` did not match the output and the
  pooled values were shifted); ``compute_output_shape`` of the
  ``"conv"`` mode no longer counts ``padding``, which the mode does not
  use; and ``norm`` also accepts a normalization layer, as documented.
- ``Conv_Bn_Activation`` keeps the length of its input with the "same"
  padding and ``stride`` 1 for even kernel sizes: it used to be one
  sample longer with an even dilation, and one sample shorter with the
  ordering ``"c"``.
- ``kernel_initializer`` of the squeeze-and-excitation block (the
  attention ``se`` of ``ECG_CRNN``, ``ECG_SEQ_LAB_NET`` and the RR LSTM
  models) and of ``clf`` of ``ECG_CRNN`` and ``ECG_SEQ_LAB_NET`` reaches
  the layers now; they were built with the default initializer.
- A ``CFG`` keeps its two views, the key and the attribute, together
  when items come or go: ``del config.key`` deletes the key as well (it
  left it, so that ``**config`` went on passing it on), ``del
  config[key]`` the attribute, and ``clear``, ``popitem``, ``setdefault``
  and ``|=`` act on both. ``copy()`` and ``|`` return a ``CFG`` with
  both views, not a plain ``dict``. The mish and swish blocks of the
  VGG and CPSC backbones have no ``kw_activation`` now, as their
  configs say.
- ``CkptMixin.from_checkpoint`` raises ``ValueError`` and says why
  when the checkpoint stores no train config, as one saved with a
  ``train_config`` that is not a dict does: it raised an
  ``AssertionError`` without a message, or said that the file may be
  corrupted. An error of the model rebuilt from the stored model
  config, as with a block that is not registered when loading, is
  reported as one of the model, not of the file.
- The readers ``CINC2020`` and ``CINC2021`` keep ``db_dir`` as the base
  class resolved it. ``db_dir_base``, from which their datasets write
  the split files, and the reader of CinC 2021 its record lists, was
  the path as it was given: with ``~``, or a relative path, a path
  under the working directory, and listing the records of CinC 2021
  raised ``FileNotFoundError``. Without ``db_dir``, the two readers
  raised ``TypeError`` instead of using the default storage path.

`0.0.33 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.32...v0.0.33>`__ - 2026-10-11
----------------------------------------------------------------------------------------

Added
~~~~~

- Add ``torch_ecg.utils.seed_everything`` (alias of ``DEFAULTS.set_seed``)
  and ``torch_ecg.utils.worker_init_fn``, a ``worker_init_fn`` for
  ``torch.utils.data.DataLoader`` which reseeds ``DEFAULTS.RNG`` per
  worker: PyTorch only reseeds the global ``random`` / ``torch`` /
  ``numpy.random`` states in workers, so with the default ``fork`` start
  method every worker inherited a copy of the parent's
  ``DEFAULTS.RNG`` and all workers produced identical random streams
  for the augmentations.
- Add ``codecov.yml`` with flag carry-forward, matching the tiered CI
  (see below).
- ``test_download.py``: regression tests for path traversal in tar
  extraction (sibling directory, ``..``, absolute member names,
  symlink/hardlink escapes).

Changed
~~~~~~~

- CI workflow fixes: the docs workflow's concurrency group is now scoped
  per ref (the previous global ``pages`` group with ``cancel-in-progress``
  let any PR's docs build cancel the docs builds of master/dev and of
  every other open PR); the test workflow also triggers on master pushes
  (validates the true merge commit and refreshes the codecov baseline);
  an ``ubuntu-24.04`` canary job paves the way for the ``ubuntu-22.04``
  runner deprecation (full removal 2027-04); various workflow cleanups
  (obsolete ``setup.py install_egg_info`` workaround removed, dead
  ``importlib-metadata`` pin dropped, unused Hatch install removed,
  archived ``actions-ecosystem`` action replaced with the ``gh`` CLI).
- Drop support for Python 3.9 (end-of-life since 2025-10; the latest
  torch already requires >=3.10) and add Python 3.14:
  ``requires-python >= 3.10``, classifiers 3.10-3.14, and the CI matrix
  becomes ``3.10 / 3.11 / 3.12 / 3.13 / 3.14`` (3.11 was previously
  missing from the matrix; 3.13/3.14 were tested but not listed in the
  classifiers).
- Replace the ``pyEDFlib`` dependency with the actively maintained
  pure-Python ``edfio`` (pyEDFlib's last PyPI release was 2025-06, with
  no wheels for newer Python versions). The EDF reading used by the
  NSRR readers (e.g. SHHS) now goes through a small
  ``pyedflib.EdfReader``-compatible adapter on top of ``edfio``
  (``torch_ecg.databases._edf``), so no reader code changes and no
  behavior changes; verified by a round-trip test in ``test_base.py``.
  This also unblocks Python 3.14 (pyEDFlib was the only dependency
  without compatible wheels). ``Cython``, which was only needed to
  build ``pyEDFlib`` from source, is dropped from the dependencies.
- Unify all randomness of the augmenters on ``DEFAULTS.RNG``
  (``mixup``, ``cutmix``, ``random_masking``, ``stretch_compress``,
  ``baseline_wander`` and the ``AugmenterManager`` used to draw from the
  Python ``random`` module). NOTE this changes the random streams: old
  seeds no longer reproduce old results.
- ``DEFAULTS.set_seed`` now also seeds the global ``numpy.random``
  state (see the in-code comment for the rationale); it used to seed
  ``random`` and ``torch`` but not ``numpy.random``. The legacy
  ``numpy.random`` state is seeded with ``seed % 2**32`` since
  ``np.random.seed`` rejects values beyond 32-bit.
- Tiered CI (``run-pytest.yml``): pull requests and dev pushes run the
  fast lane (``pytest -m "not db"``), while the full suite including all
  database-downloading tests runs nightly and on manual dispatch
  (``workflow_dispatch`` input ``suite``). All test modules that
  downloaded databases at import (collection) time now download in
  session-scoped fixtures marked ``db`` which skip gracefully on
  download failure. Jobs get an explicit ``timeout-minutes`` so that a
  job killed by GitHub's 6-hour limit fails visibly instead of showing
  up as "cancelled".
- Replace the Dropbox-hosted remote-model test fixtures of
  ``test_utils_nn.py`` with GitHub release assets
  (``test-assets-v1``), since the Dropbox links are traffic-suspended.

Fixed
~~~~~

- Fix an import-time race in the one-time ``database_citation.csv``
  migration in ``CitationMixin``: the ``unlink()`` after merging is now
  ``missing_ok=True``. On Python 3.14+ the Linux default multiprocessing
  start method is forkserver (not fork), so ``DataLoader`` workers
  re-import the package concurrently; two workers could both pass the
  ``exists()`` check and both delete the file, and the loser crashed
  with ``FileNotFoundError`` at import (observed as ``DataLoader worker
  exited unexpectedly`` failing CI on 3.14).
- Harden the safe tar extraction in ``download.py``, completing the
  CVE-2007-4559 mitigation introduced in 2022 (commit 8f22086a), which
  correctly blocked the primary ``..``/absolute-path vectors: the
  membership check now uses ``os.path.realpath`` +
  ``os.path.commonpath`` instead of string-prefix ``commonprefix``
  (which a sibling directory whose name merely starts with the
  destination's name could bypass), additionally refuses to extract
  members *through* symlink/hardlink members (which ``extractall``
  would create first and then follow outside the destination), and
  validates that link members point inside the destination.
- Remove all ``eval`` calls from the package (15 sites): config-driven
  code execution in ``make_attention_layer`` (unknown names now always
  raise ``ValueError``) and ``setup_criterion`` (the ``"nn."``-prefixed
  path now uses ``getattr``); replaced dynamic name resolution with
  ``getattr`` / ``globals()`` / ``locals()`` / explicit dicts in
  ``cfg.py``, ``misc.py``, ``utils_signal.py``, ``utils_metrics.py``
  (including the wave-delineation metric collection in
  ``compute_metrics_waveform`` and its copy in
  ``ludb.compute_metrics``), ``utils_nn.py``, ``databases/base.py``,
  ``ecg_arrhythmia_knowledge.py``, and the ``plot`` methods of
  ``cinc2020``/``cinc2021``/``cpsc2021``/``sph``/``ludb``. Behavior is
  unchanged except that invalid names now raise the documented errors
  instead of executing arbitrary expressions.
- ``misc.timeout`` now uses a synchronous SIGALRM-based timer on POSIX
  main threads. The previous ``threading.Timer`` +
  ``PyThreadState_SetAsyncExc`` injection delivers the exception only
  at bytecode boundaries and could deadlock with the interpreter's
  exception machinery (first observed hanging CI on Python 3.11 for
  hours); the thread-injection fallback is kept for Windows and
  non-main threads. ``test_read_event_scalars`` (downloads a real
  TensorBoard event file at test time) is now marked ``db`` so the
  core CI lane stays network-free.
- Harden ``CFG`` in place (public API unchanged):

  - dict-typed fields are converted with the base ``CFG`` class instead
    of ``self.__class__``, fixing the crash of CFG subclasses with
    stricter constructors (documented as ``_KNOWN_ISSUES`` in
    ``components/outputs.py``: ``ClassificationOutput(..., d={"d": 1})``
    used to raise ``AssertionError``); the issue notes are removed
  - keys that would shadow the dict API (``keys``/``items``/``get``/...)
    are now rejected with a ``ValueError`` instead of silently breaking
    the container
  - ``update`` deep-copies mapping values that replace non-mapping ones
    (e.g. ``None``), so the updated config no longer shares mutable
    values with the config it was updated from
  - ``__repr__``/``__str__`` keep callable values as ``<callable: ...>``
    placeholders instead of silently hiding them
  - explicit ``__deepcopy__`` that bypasses subclass ``__init__`` and
    rebuilds both the item and the attribute views; the pickle format is
    untouched, so previously saved checkpoints still load
- ``BaselineWanderAugmenter`` is fully vectorized and no longer spawns
  two ``multiprocessing.Pool`` instances per forward call (each forward
  now takes milliseconds instead of process-pool startup costs, and the
  fork-related duplication of random streams and Windows ``spawn``
  incompatibilities are gone). The baseline wander amplitude and the
  Gaussian noise are now scaled by the ECG amplitude as documented
  (``ampl_ratio`` are ratios of the signal amplitude); they used to be
  used as absolute values, with the per-lead amplitude computed but
  never used.

`0.0.32 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.31...v0.0.32>`__ - 2026-10-08
----------------------------------------------------------------------------------------

Added
~~~~~

- Implement a generic `Registry` class and establish registries for backbones, models,
  attention layers, preprocessors, augmenters, optimizers, schedulers, and losses.
- Add `forward_features` and `compute_features_output_shape` methods to all CNN
  backbones to provide a standardized API for SSL and feature extraction.

Changed
~~~~~~~

- Refactor `ECG_CRNN`, `PreprocManager`, `AugmenterManager`, and `BaseTrainer` to
  utilize the new registry system for dynamic component construction and decoupling.
- Enhance `SizeMixin` to support static shape inference for feature maps.
- Make the function `remove_spikes_naive` in `torch_ecg.utils.utils_signal`
  support 2D and 3D input signals.
- Use `save_file` and `load_file` from the `safetensors` package for saving
  and loading files in place of `torch.save` and `torch.load` in the `CkptMixin`
  class in `torch_ecg.utils.utils_nn`.
- Add retry mechanism to the `http_get` function in
  `torch_ecg.utils.download` module.
- Add length verification in the `http_get` function in
  `torch_ecg.utils.download` module.
- Harden the `http_get` function in `torch_ecg.utils.download` module:
  retry and raise clear errors on persistent 202 (Accepted) queued
  downloads (e.g. figshare portal domains), refuse to save HTML error
  pages as archive files, and raise on empty (0-byte) downloads,
  instead of silently writing broken files.
- Replace dead or unreliable database download URLs: the mirror of the
  CPSC2019 training set and the CACHET-CADB-Mini / SPH-Mini test subsets
  now point to Zenodo records; SPH and CACHET-CADB now
  use the central `ndownloader.figshare.com` file URLs (portal domains
  put downloads behind a queue that replies 202).
- Move data downloads in database tests out of the module level (the
  pytest collection phase) into session-scoped fixtures which skip the
  test module on download failure, and mark those tests with the new
  `db` marker.
- Fix the best-model checkpointing in `BaseTrainer`: the snapshot of the
  best weights is now a detached CPU copy (it used to be a reference to
  the parameter tensors and drifted along with the training), it is
  written to disk immediately when the monitored metric improves (so
  that the best weights survive a crash of the training process), and
  the saved file and the return value of `train()` now contain the
  best-epoch weights instead of the final-epoch weights. `CkptMixin.save`
  gains a `state_dict` parameter, and `BaseTrainer` falls back to
  `torch.save` for models without a `save` method.
- Make `BaseTrainer.resume_from_checkpoint` raise an explicit
  `NotImplementedError` explaining why resuming is not supported by the
  current checkpoint format (it used to be a silent, untested
  half-implementation), and log the error detail when removing outdated
  checkpoints fails.
- Fix the `thr` argument of `ClassificationMetrics`, which was silently
  ignored end-to-end (`__call__` dropped it, and `compute` did not
  forward it to `metrics_from_confusion_matrix`), so passing e.g.
  `thr=0.3` always computed metrics at the default 0.5.
- Fix `json.dump` misuse in `MITDBDataset` and `CINC2021Dataset` (missing
  file-object argument), which crashed `_slice_data` with
  `force_recompute=True` after the full recomputation.
- Fix the `weight_mask` branch in `MITDBDataset` for the `af_event` task:
  the condition never held (`task == [list]` instead of membership
  testing), and once fixed, the categorical `rhythm_mask` crashed
  `generate_weight_mask` (binary-only). The `af_event` labels are now
  binarized (AF vs non-AF, as for the `rr_lstm` task) before the weight
  mask is generated; the multiclass `rhythm_segmentation` target gets no
  weight mask.
- Fix `PhysioNetDataBase.download` silently doing nothing when the AWS
  CLI is unavailable and the database has no compressed archive URL: it
  logged "Downloading the uncompressed version..." but returned without
  downloading; it now falls through to `wfdb.dl_database`.
- Fix the `.T` transpose in `preprocess_multi_lead_signal`, which
  reversed all axes and corrupted outputs for 3-D (batched) channel_last
  inputs; only the last two axes are swapped now.
- Validate at construction time that the torch `Resample` preprocessor
  has `dst_fs` or `siglen` set (with `fs` alone it used to crash at
  `forward` time with an obscure message).
- Enhance the pytorch `preprocessors` module: all preprocessors now have
  pure PyTorch implementations, and NumPy fallbacks for NumPy array inputs.

Deprecated
~~~~~~~~~~

Removed
~~~~~~~

Fixed
~~~~~

- Robustly handle dimension inference and initialization in `ECG_CRNN` models,
  especially for cases with `None` or `Identity` modules.
- Address several compatibility issues for Python 3.13, including docstring
  indentation and `NaN` comparisons in dataclasses.
- Improve error handling and encoding robustness in `CitationMixin` when
  reading cache files.
- Resolve CodeQL warnings regarding incomplete URL substring sanitization in tests.
- Correctly update the `_df_metadata` attribute of the `PTBXL` database reader
  classes after filtering records.
- Enhance the `save` method of the `torch_ecg.utils.utils_nn.CkptMixin` class:
  non-safe items in the configs are removed before saving the model.
- Fix errors when monitor is specified while the validation dataloader is not
  provided in the `torch_ecg.components.BaseTrainer` class.
- Enhance the `save_checkpoint` method of the `torch_ecg.components.BaseTrainer` class:
  non-safe items in the configs are removed before saving the model.
- Fix potential errors when deepcopying a `torch_ecg.cfg.CFG` object:
  previously, deepcopying such an object like `CFG({"a": {1: 0.1, 2: 0.2}})`
  would result in an error.
- Fix potential bugs in contextmanager `torch_ecg.utils.timeout`: restore the previously
  installed SIGALRM handler after use, cancel any pending alarm reliably in a finally block,
  avoid installing a handler when duration <= 0 (preventing unintended global side-effects),
  and thereby eliminate spurious `TimeoutError` exceptions that could be triggered later by
  unrelated signal.alarm calls due to the old implementation not reinstating the original handler.
- Fix bugs in utility function `torch_ecg.utils.make_serializable`: the previous implementation
  does not drop some types of unserializable items correctly. Two additional parameters
  `drop_unserializable` and `drop_paths` are added.
- Fix ``CkptMixin.save()`` silently truncating checkpoint filenames that contain
  decimal values (e.g. ``…metric_0.91``): ``pathlib.Path.with_suffix(".safetensors")``
  treated ``.91`` as the existing suffix and replaced it, producing
  ``…metric_0.safetensors`` instead of the correct ``…metric_0.91.safetensors``.
  The method now appends ``.safetensors`` for paths without a recognised
  extension, and returns the final ``Path`` used so callers can track it.
- Fix ``BaseTrainer`` checkpoint cleanup permanently failing: ``saved_models``
  stored the raw stem path while the actual file on disk had a ``.safetensors``
  suffix, causing every ``os.remove()`` call to raise ``FileNotFoundError``.
  The trainer now stores the path returned by ``save_checkpoint()``, and handles
  both single-file (``os.remove``) and directory (``shutil.rmtree``) checkpoints.

Security
~~~~~~~~

`0.0.31 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.30...v0.0.31>`__ - 2025-01-28
----------------------------------------------------------------------------------------

Added
~~~~~

- Add functions for downloading PhysioNet data from AWS S3. It is now made
  the default way to download data from PhysioNet.
- Add ``easydict`` as a dependency for backward compatibility (loading
  old models using safe-mode ``torch.load`` with ``weights_only=True``.
  Extra dependencies are added with
  ``torch.serialization.add_safe_globals``).

Changed
~~~~~~~

- Test files (in the ``sample-data`` directory) are updated.
- Add keyword argument ``weights_only`` to ``from_checkpoint`` and
  ``from_remote`` methods of the models (indeed the ``CkptMixin``
  class). The default value is ``"auto"``, which means the behavior is
  the same as before. It checks if ``torch.serialization`` has
  ``add_safe_globals`` attribute. If it does, it will use safe-mode
  ``torch.load`` with ``weights_only=True``. Otherwise, it will use
  ``torch.load`` with ``weights_only=False``.

Deprecated
~~~~~~~~~~

- Support for Python 3.7, 3.8 is deprecated. The minimum supported Python
  version is now 3.9. In the ``pyproject.toml`` file, the field
  ``requires-python`` is updated from ``>=3.7`` to ``>=3.9``.

Removed
~~~~~~~

- Restrictions on the version of ``wfdb`` and ``numpy`` packages are
  removed.

Fixed
~~~~~

- Fix IO issues with several PhysioNet databases.

Security
~~~~~~~~

- Models are now loaded using safe-mode ``torch.load`` with
  ``weights_only=True`` by default.

`0.0.30 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.29...v0.0.30>`__ - 2024-10-10
----------------------------------------------------------------------------------------

Added
~~~~~

- Add support for AWS S3 in the download utility function ``http_get``
  in the ``torch_ecg.utils.download`` module. PhysioNet now provides
  data download links from AWS S3, and the download utility function
  can now handle these links if AWS CLI is installed. This feature is
  implemented but not put into use yet.

Changed
~~~~~~~

- Change the default value of the ``method`` argument of the
  ``torch_ecg.utils.utils_signal.resample_irregular_timeseries`` function
  from ``"spline"`` to ``"interp1d"``. The former is probably not
  correctly implemented.
- Update the logger classes: add checking of the write access of the
  ``log_dir``. If the directory is not writable, the default log dir
  ``~/.cache/torch_ecg/logs`` is used (ref. ``torch_ecg.cfg.DEFAULTS.log_dir``).
- Update the selection mechanism of the final model for the trainer
  classes: if no monitor is specified, the last model is selected by
  default (previously, no model was selected and saved).
- The main part of the ``_setup_criterion`` method of the ``BaseTrainer``
  class is moved to the function ``setup_criterion`` in the
  ``torch_ecg.models.loss`` module. The method is simplified and
  enhanced.

Deprecated
~~~~~~~~~~

- Script ``setup.py`` is deprecated. The package building system is
  switched to ``hatch``.

Removed
~~~~~~~

- Remove redundancy in base trainer classes: identical ``if`` blocks
  are removed from the ``_setup_criterion`` method of the ``BaseTrainer``
  class.

Fixed
~~~~~

- Fix potential error in getting model name in the trainer classes.
- Fix bugs in the ``CINC2020`` and ``CINC2021`` database reader classes
  for parsing the header files.

`0.0.29 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.28...v0.0.29>`__ - 2024-07-21
----------------------------------------------------------------------------------------

Added
~~~~~

- Add keyword argument ``with_suffix`` to function
  ``torch_ecg.utils.misc.get_record_list_recursive3``.
- Add function ``_download_from_google_drive`` to the
  ``torch_ecg.utils.download`` module for downloading files from Google
  Drive.
- Add ``gdown`` as a dependency in the ``requirements.txt`` file.
- Add database reader class ``PTBXLPlus`` for the PTB-XL+ database in
  ``torch_ecg.databases.physionet_databases``.
- Add github-release job to the publish action for creating a release
  on GitHub automatically.

Changed
~~~~~~~

- Improve the main training loop method of the base trainer class
  ``torch_ecg.components.trainers.BaseTrainer``.
- Allow passing additional keyword arguments to pass to ``requests.head``
  in the ``url_is_reachable`` function of the ``torch_ecg.utils.download``
  module (via adding the ``**kwargs`` argument).
- Restrict version of ``numpy`` to be ``<=2.0.0`` in the
  ``requirements.txt`` file. ``numpy`` version ``2.0.0`` is a breaking
  update, and a large proportion of the dependencies of this project
  are not compatible with it yet.
- Enhance the ``cls_to_bin`` function and rename it to ``one_hot_encode``
  in the ``torch_ecg.utils.utils_data`` module.

Fixed
~~~~~

- Enhance compatibility for different ``pandas`` versions.
- Fix errors for taking length of an empty database reader class.

Security
~~~~~~~~

- Fix code scanning alert - Incomplete regular expression for hostnames
  `#21 <https://github.com/DeepPSP/torch_ecg/pull/21>`__.
- Fix code scanning alert - Incomplete URL substring sanitization
  `#23 <https://github.com/DeepPSP/torch_ecg/pull/23>`__.

`0.0.28 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.27...v0.0.28>`__ - 2024-04-02
----------------------------------------------------------------------------------------

Added
~~~~~

- Add CD workflow for the publish action with GitHub Action.
- Add an optional argument ``return_fs`` for the ``load_data``
  method for the database reader classes. If ``True``, the sampling
  frequency of the record is returned along with the data as a tuple.
  To keep the behavior consistent, the default value is ``False``.
- Add an optional parameter ``fs`` for the function ``compute_receptive_field``
  in the ``torch_ecg.utils.utils_nn`` module. If ``fs`` is provided, the
  receptive field is computed based on the sampling frequency.
- Add method ``compute_receptive_field`` for several convolutional neural
  network models (layers) in the ``torch_ecg.models._nets`` module.
- Add helper function ``make_serializable`` in the ``torch_ecg.utils.misc``
  module for making an object serializable (with the ``json`` package).
  It will convert all ``numpy`` arrays to ``list`` in an object, and
  also convert ``numpy`` data types to python data types in the object
  recursively.
- Add helper function ``url_is_reachable`` in the ``torch_ecg.utils.download``
  module for checking if a URL is reachable.
- Add database reader class ``PTBXL`` for the PTB-XL database in
  ``torch_ecg.databases.physionet_databases``.
- Add class method ``from_remote`` for ``CkptMixin`` classes. It is used
  to load a model from a remote location (e.g., a URL) directly.
- Add ``sphinx-emoji-favicon`` as a dependency for generating the favicon
  for the documentation.
- Add utility function ``ecg_plot`` from
  `ecg-image-kit <https://github.com/alphanumericslab/ecg-image-kit/.>`__.
- Add ``pyarrow`` as a dependency in the ``requirements.txt`` file.
- Add benchmark study ``train_crnn_cinc2023`` for the CinC2023 challenge.

Changed
~~~~~~~

- Change the default value ``reset_index`` of the utility function
  ``torch_ecg.utils.utils_data.stratified_train_test_split`` from
  ``True`` to ``False``.
- Enhance the decorator ``torch_ecg.utils.misc.add_kwargs`` so that
  the signature of the decorated function is also updated.
- Update the documentation: use ``sphinx_toolbox.collapse`` and
  ``sphinxcontrib.bibtex``; add citation info in the index page.
- Make ``Dataset`` classes accept slice index for the ``__getitem__``
  method.

Deprecated
~~~~~~~~~~

- Support for Python 3.6 is deprecated. The minimum supported Python
  version is updated to 3.7.

Removed
~~~~~~~

- Remove broken links in the docstrings of the database reader classes.
- Remove unused scripts ``formatting.sh`` and ``push2pypi.sh``.

Fixed
~~~~~

- Fix errors in the decorator ``torch_ecg.utils.misc.add_kwargs``
  when a bound method is decorated.
- Fix bugs related to data overflow for preprocessor classes that
  work with ``numpy`` arrays as reported in issue
  `#12 <https://github.com/DeepPSP/torch_ecg/issues/12>`__.
- Fix bugs in augmentor class ``StretchCompress`` in the
  ``torch_ecg.augmenters`` module.
- Fix dtype error when calling ``compute_class_weight`` from
  ``sklearn.utils``.
- Fix the issue when handling nan values in in computing metrics.
- Fix errors for the ``ApneaECG`` database reader class when passing
  a path that does not exist or a path that contains no records at
  initialization.

`0.0.27 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.26...v0.0.27>`__ - 2023-03-14
----------------------------------------------------------------------------------------

Added
~~~~~

- Add default configs for blocks of the ``ResNet`` model in the
  ``torch_ecg.models.cnn`` module.
- Add ``RegNet`` model in the ``torch_ecg.models.cnn`` module.
- Add ``CutMix`` augmentor in the ``torch_ecg.augmenters`` module.
- Add support for ``torch.nn.Dropout1d`` in the models.
- Add ``.readthedocs.yml`` to the project. The documentation is
  now hosted on Read the Docs besides GitHub Pages.

Changed
~~~~~~~

- Move ``torch_ecg.utils.preproc`` to ``torch_ecg.utils._preproc``.
- Allow ``embed_dim`` of ``SelfAttention`` layer not divisible by
  ``num_heads`` via adding a linear projection layer before the
  multi-head attention layer.
- Documentation is largely improved.

Deprecated
~~~~~~~~~~

- Drop compability for older versions of ``torch`` (1.5 and below).

Removed
~~~~~~~

- Remove ``protobuf`` from the ``requirements.txt`` file.
- Clear unused methods in the ``CINC2020`` and ``CINC2021`` database
  reader classes.
- Clear unused layers in the ``torch_ecg.models._nets`` module.
- Remove the ``torch_ecg.utils._pantompkins`` module. It contains
  the implementation of the Pan-Tompkins algorithm for QRS detection,
  modified from old versions of the ``wfdb`` package. It is moved to
  the ``legacy`` folder of the project.
- Remove ``WandbLogger`` class from the ``torch_ecg.components.loggers``
  module.

Fixed
~~~~~

- Fix bugs when passing ``units=None`` for the ``load_data`` method
  of the PhysioNet database reader classes.

`0.0.26 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.25...v0.0.26>`__ - 2022-12-25
----------------------------------------------------------------------------------------

Added
~~~~~

- Add a default ``load_data`` method for physionet databases reader
  classes in the base class ``PhysioNetDataBase``. In most cases,
  in the inherited classes, one does not need to implement the
  ``load_data`` method, as the default method is sufficient. This
  method is a slight improvement over ``wfdb.rdrecord``.
- Add decorator ``add_kwargs`` in the ``torch_ecg.utils.misc`` module
  for adding keyword arguments to a function or method.
- Add functions ``list_databases``, ``list_datasets`` in the
  ``torch_ecg.datasets`` module for listing available databases reader
  classes and ``Dataset`` classes.
- Add ``save`` method for the ``CkptMixin`` class. It is used to save
  the model to a file.
- Add ``_normalize_leads`` a method of the base ``_DataBase`` class
  in the ``torch_ecg.databases.base`` module. It is used to normalize
  the names of the ECG leads.
- Add subsampling functionality for database reader classes.
- Add benchmark study ``train_mtl_cinc2022`` for the CinC2022 challenge.
- Add ``CITATIONS.bib`` file for storing BibTeX entries of the
  papers related to the project.
- Add 10 sample data from the CPSC2018 database for testing in the
  ``sample-data`` directory.

Changed
~~~~~~~

- Use ``CitationMixin`` from the ``bib-lookup`` package as the base
  class for the ``DataBaseInfo`` class in ``torch_ecg.databases.base``.
- Use ``CitationMixin`` as one of the base classes for the models
  in ``torch_ecg.models``.
- Allow dummy (empty) preprocessor managers, a warning instead of an
  error is raised in such cases.
- Enhance error message for the computation of metrics.
- Add keyword argument ``requires_grad`` and ``include_buffers`` to
  the ``torch_ecg.utils.utils_nn.compute_module_size`` function.
  The ``dtype`` argument is removed as the data type of the model
  is now inferred from the model itself.
- Improve several database reader classes: ``CPSC2018``, ``CPSC2021``,
  ``CINC2017``, ``ApneaECG``, ``MITDB``, ``SPH``.
- Add asymmetric zero pad for convolution layers, so that when
  ``stride = 1`` and ``kernel_size`` is even, strict ``"same"``
  padding is conducted.
- Use loggers instead of ``print`` in database reader classes.
- Integrate code coverage into the CI workflow. The coverage report
  is generated and uploaded to Codecov.
- More unit tests are added, and the existing ones are updated.
  Code coverage is largely improved.

Deprecated
~~~~~~~~~~

- Drop compatibility for ``tqdm`` < 4.29.1

Removed
~~~~~~~

- Remove unused rpeaks detection methods in the ``torch_ecg.utils.rpeaks``
  module.
- Remove ``_normalize_leads`` method in ``LUDB`` database reader class.
- Remove unused functions in the file of the ``CPSC2020`` database reader
  class.

Fixed
~~~~~

- Fix bugs in the config class ``torch_ecg.cfg.CFG``.
- Fix errors in the ``plot`` method of ``CINC2020`` and ``CINC2021``
  database reader classes.

Security
~~~~~~~~

- `CVE-2007-4559 <https://github.com/advisories/GHSA-gw9q-c7gh-j9vm>`__
  patch: Fix a potential security vulnerability in the
  ``torch_ecg.utils.download.http_get`` function.

`0.0.25 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.23...v0.0.25>`__ - 2022-10-08
----------------------------------------------------------------------------------------

Added
~~~~~

- Add docstring utility function ``remove_parameters_returns_from_docstring``
  in ``torch_ecg.utils.misc``.
- Add abstract property ``database_info`` to the base class ``_DataBase`` in
  ``torch_ecg.databases.base`` so that when implementing a new database reader
  class that inherits from the base class, its ``DataBaseInfo`` must be
  implemented and assigned to the property.
- Add method ``get_citation`` to the base abstract class ``_DataBase`` in
  ``torch_ecg.databases.base`` which enhances the process for getting citations
  for the databases.
- Add database reader class ``CACHET_CADB`` for the CACHET-CADB database in
  ``torch_ecg.databases.other_databases``.
- Add ``download`` method for the base abstract class ``CPSCDataBase`` in
  ``torch_ecg.databases.base``.

Changed
~~~~~~~

- Improve the warning message for passing an non-existing path when
  initializing a database reader class.
- Change the default behavior of the ``download`` method for
  ``PhysioNetDataBase`` class: default to download the compressed
  version of the database.
- Update the ``README`` file in the ``torch_ecg/databases`` directory.

Fixed
~~~~~

- Use ``register_buffer`` in custom loss classes for constant tensors
  to avoid potential device mismatch issues.
- Rename and update the data file ``physionet_dbs.csv.tar.gz`` to
  ``physionet_dbs.csv.gz`` to comply with the changement of the
  ``pandas.read_csv`` function from version 1.4.x to 1.5.x.
- Fix the incorrect usage of ``NoReturn`` type hints. It is replaced
  with ``None`` to indicate that the function/method does not return
  anything.

0.0.24 - 2022-08-13 [YANKED]
-----------------------------

This release was yanked.

`0.0.23 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.22...v0.0.23>`__ - 2022-08-09
----------------------------------------------------------------------------------------

Added
~~~~~

- Add ``collate_fn`` as an optional argument for ``BaseTrainer`` class
  in ``torch_ecg.components.trainers``.

Changed
~~~~~~~

- Let ``db_dir`` attribute of the database reader classes be absolute
  when instantiated, to avoid potential ``pathlib`` errors.
- Update utility function ``torch_ecg.utils.utils_nn.adjust_cnn_filter_lengths``:
  avoid assigning unnecessary fs to dict-type config items; change default
  value of the ``pattern`` argument from ``"filter_length|filt_size"`` to
  ``"filter_length|filter_size"`` to avoid unintended changement of configs
  for ``BlurPool`` (in ``torch_ecg.models._nets``).
- Enhance error message for ``BlurPool`` in ``torch_ecg.models._nets``.

`0.0.22 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.21...v0.0.22>`__ - 2022-08-05
----------------------------------------------------------------------------------------

Changed
~~~~~~~

- Make utility function ``torch_ecg.utils.utils_data.default_collate_fn``
  support ``dict`` type batched data.
- Update docstrings of several metrics utility functions in
  ``torch_ecg.utils.utils_metrics``.

`0.0.21 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.20...v0.0.21>`__ - 2022-08-01
----------------------------------------------------------------------------------------

Added
~~~~~

- Add utility function ``get_kwargs`` in ``torch_ecg.utils.misc`` for
  getting (keyword) arguments from a function/method.
- Add AHA diagnosis statements in ``torch_ecg.databases.aux_data``.
- Add argument ``reset_index`` to the utility function
  ``torch_ecg.utils.utils_data.stratified_train_test_split``.
- Add ``typing-extensions`` as a dependency in the ``requirements.txt``
  file.
- Add database reader class ``QTDB`` for the QTDB database in
  ``torch_ecg.databases.physionet_databases``.

Changed
~~~~~~~

- Enhance data handling (typicall when using the ``load_data`` method of
  the database reader classes) with precise dtypes via
  ``torch_ecg.cfg.DEFAUTLS``.
- Update the setup of optimizer for the base trainer class
  ``torch_ecg.components.trainers.BaseTrainer``.
- Update the ``DataBaseInfo`` class for the ``SPH`` database.
- Update the ``README`` file in the ``torch_ecg/databases`` directory.
- Update plotted figures of the benchmark studies.
- Rename ``SequenceLabelingOutput`` to ``SequenceLabellingOutput``
  (typo fixed) in the ``torch_ecg.components.outputs`` module.
- Enhance docstring of ``LUDB`` database reader class via updating its
  ``DataBaseInfo`` class.
- Append the ``_ls_rec`` method as the last step in the ``download``
  method of the database reader classes.
- Change ``torch_ecg.utils.utils_data.ECGWaveForm`` from a ``namedtuple``
  to a ``dataclass``.

Removed
~~~~~~~

- ``bib_lookup.py`` is removed from the project. It is now delivered in
  an isolated package ``bib_lookup`` published on PyPI, and added as a
  dependency in the ``requirements.txt`` file.
- Remove unnecessary script ``exec_git.py``.
- Remove ``joblib`` in the ``requirements.txt`` file.

`0.0.20 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.19...v0.0.20>`__ - 2022-06-15
----------------------------------------------------------------------------------------

Added
~~~~~

- Add database reader class ``SPH`` for the SPH database in
  ``torch_ecg.databases.other_databases``.
- Add ``dataclass`` ``DataBaseInfo`` for storing information of a
  database. It has attributes ``title``, ``about``, ``note``,
  ``usage``, ``issues``, ``reference``, etc., and has a method
  ``format_database_docstring`` for formatting the docstring of a
  database reader class. The generated docstring can be assigned to
  corresponding database reader class via the ``add_docstring``
  decorator (in ``torch_ecg.utils.misc``).
- Add default cache directory ``~/.cache/torch_ecg`` for storing
  downloaded data files, model weight files, etc.
- Add helper function ``is_compressed_file`` for checking if a file is
  compressed in ``torch_ecg.utils.download``.

`0.0.19 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.18...v0.0.19>`__ - 2022-06-09
----------------------------------------------------------------------------------------

Added
~~~~~

- Add argument ``relative`` to the utility function ``get_record_list_recursive3``.
- Add attribute ``_df_records`` to the database reader classes. The attribute
  stores the DataFrame of the records of the database, containing paths to the
  records and other information (labels, demographics, etc.).

Fixed
~~~~~

- Fix bugs in the download utility function ``http_get``.
- Fix bugs in the database reader classe ``CPSC2021``.

`0.0.18 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.16...v0.0.18>`__ - 2022-06-05
----------------------------------------------------------------------------------------

Added
~~~~~

- Add property ``in_channels`` for the models.The number of input channels
  is stored as a private attribute ``_in_channels``, and the property
  ``in_channels`` makes it easier to access the value.
- Add warning message to the ``download`` method of the ``CPSC2019`` database
  reader class.
- Add ``get_absolute_path`` method for the database reader classes to
  uniformly handle the path operations.

Changed
~~~~~~~

- All all absolute imports are replaced with relative imports.
- Update citation and images for several benchmark studies
- Update the ``downlaod`` link for the ``CPSC2019`` database reader class
  (ref. property ``torch_ecg.databases.CPSC2019.url``).

Removed
~~~~~~~

- Remove the ``torch_ecg.utils.misc.deprecate_kwargs`` decorator. It is
  delivered in an isolated package ``deprecate_kwargs`` published on PyPI,
  and added as a dependency in the ``requirements.txt`` file.

Fixed
~~~~~

- Fix errors in the ``_ls_rec`` method of the ``CPSC2019`` database reader
  class.
- Fix bugs in the ``torch_ecg.utils.misc.deprecate_kwargs`` decorator.
- Fix the issue that ``tensorboardX`` is incompatible with the latest version
  of ``protobuf``.

0.0.17 - 2022-05-03 [YANKED]
-----------------------------

This release was yanked.

`0.0.16 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.15...v0.0.16>`__ - 2022-04-28
----------------------------------------------------------------------------------------

Added
~~~~~

- Add method ``_categorize_records`` for the ``MITDB`` database reader class,
  categorize records by specific attributes. Related helper properties
  ``beat_types_records`` and ``rhythm_types_records`` are added.
- Add method ``_aggregate_stats`` for the ``MITDB`` database reader class.
  Related helper properties ``df_stats`` and ``db_stats`` are added.
- Add  function ``cls_to_bin`` for converting categorical (typically multi-label)
  class labels to binary class labels (2D array with 0/1 values).
- Add context manager ``torch_ecg.utils.misc.timeout`` for setting a timeout for
  a block of code.
- Add context manager ``torch_ecg.utils.misc.Timer`` to time the execution of
  a block of code.
- Add module ``torch_ecg.components.inputs`` for input data classes.
- Add class ``Spectrogram`` (in ``torch_ecg.utils``) for generating spectrogram
  input data. This class is modified from the ``torchaudio.transforms.Spectrogram``.
- Add decorator ``torch_ecg.utils.misc.deprecate_kwargs`` for deprecating keyword
  arguments of a function/method.
- Top-level module ``torch_ecg.ssl`` for self-supervised learning methods and
  models is introduced, but not implemented yet.
- Add helper function ``torch_ecg.utils.utils_nn.compute_sequential_output_shape``
  to simplify the computation of output shape of sequential models.
- ``mobilenet_v3`` model is added to the ``torch_ecg.models`` module. It is
  now available as a cnn backbone choice for the ``ECG_CRNN`` model (and for other
  downstream task models).

Changed
~~~~~~~

- Use ``numpy``'s default ``rng`` for random number generation in place
  of ``np.random`` and Python built-in ``random`` module.
- Update the ``README`` file.
- Move the function ``generate_weight_mask`` from ``CPSC2021`` dataset
  to ``torch_ecg.utils.utils_data``.
- Database reader ``MITDB`` is enhanced: add properties ``df_stats_expanded``;
  add arguments ``beat_types`` and ``rhythm_types`` to the data and annotation
  loading methods.
- Downloading function ``http_get`` is enhanced to support downloading
  normal files other than compressed files.
- Update ``__init__`` file of the ``torch_ecg.utils`` module.
- Database reader class ``CinC2017`` is updated: add property ``_validation_set``.
- The ``ECG_UNET`` model is simplified by removing the unnecessary zero padding
  along the channel axis.
- Update the ``README`` file.

Deprecated
~~~~~~~~~~

- Keyword argument ``batch_norm`` in model building blocks (ref. ``torch_ecg.models``)
  is deprecated. Use ``norm`` instead.

Removed
~~~~~~~

- Redundant functions in ``torch_ecg.utils.utils_interval`` are removed:
  ``diff_with_step``, ``mask_to_intervals``.

Fixed
~~~~~

- Remove redudant code for the ``ECG_UNET`` model which might cause error in
  computing output shapes.

`0.0.15 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.14...v0.0.15>`__ - 2022-04-14
----------------------------------------------------------------------------------------

Changed
~~~~~~~

- Use ``pathlib.Path.parents`` instead of sequence of ``pathlib.Path..parent``
  to get the parent directory of a file path.
- Type hints and docstrings of some database reader classes are enhanced:
  ``ApneaECG``, ``CINC2020``, ``CINC2021``.
- Update the ``README`` file: add citation information for the package.

`0.0.14 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.13...v0.0.14>`__ - 2022-04-10
----------------------------------------------------------------------------------------

Added
~~~~~

- Implements the lead-wise mechanism (as a method ``_assign_weights_lead_wise``)
  for the ``Conv_Bn_Activation`` layer in the ``torch_ecg.models._nets`` module.
- Implements ``assign_weights_lead_wise`` for model ``MultiScopicCNN``
  (in ``torch_ecg.models``).
- Zenodo configuration file ``.zenodo.json`` is added.

Changed
~~~~~~~

- Update the ``README`` file: add ``:point_right: [Back to TOC](#torch_ecg)``
  to the end of long sections.

Fixed
~~~~~

- Fix errors in the computation of classification metrics.

`0.0.13 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.12...v0.0.13>`__ - 2022-04-09
----------------------------------------------------------------------------------------

Added
~~~~~

- Add metrics computation class ``WaveDelineationMetrics`` for evaluating the
  performance of ECG wave delineation models.
- Add methods for computing the metrics to the output classes (in the module
  ``torch_ecg.components.outputs``).
- Add script ``push2pypi.sh`` for pushing the package to PyPI.
- Add attribute ``global_pool_size`` to the configuration of the classification
  models (``torch_ecg.models.ECG_CRNN``).

Changed
~~~~~~~

- ``flake8`` check ignore list is updated.
- ``README`` is updated.

Removed
~~~~~~~

- Usage of ``easydict`` is removed. Now we use ``torch_ecg.cfg.CFG`` for
  configuration.

Fixed
~~~~~

- Computation of the metric of `mean_error` for ECG wave delineation is corrected.
- Fix bugs in ``SpaceToDepth`` layer (``torch_ecg.models.resnet``).

`0.0.12 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.11...v0.0.12>`__ - 2022-04-05
----------------------------------------------------------------------------------------

Changed
~~~~~~~

- Some out-of-date ``sample-data`` files are updated, unnecessary files
  are removed.
- Passing a path that does not exist to a database reader class now raises
  no error, but a warning is issued instead.
- Include ``isort`` and ``flake8`` in the code formatting and linting steps.
  Code are reformatted and linted.

`0.0.11 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.10...v0.0.11>`__ - 2022-04-03
----------------------------------------------------------------------------------------

Changed
~~~~~~~

- Docstrings are cleaned up.
- Unit tests are updated.

`0.0.10 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.9...v0.0.10>`__ - 2022-04-01
----------------------------------------------------------------------------------------

Added
~~~~~

- Add ``BibLookup`` class for looking up BibTeX entries from DOIs
  of papers related to datasets and models.
- Add ``RPeaksDetectionMetrics`` class to the ``torch_ecg.components.metrics``
  module for evaluating the performance of R-peaks detection models.
- Add CI workflow for running tests via GitHub Actions.

Changed
~~~~~~~

- The loading methods (``load_data``, ``load_ann``, etc.) of the database
  reader classes are enhanced to accept ``int`` type record name argument
  (``rec``), which redirects to the record with the corresponding index
  in the ``all_records`` attribute of the database reader class.

`0.0.9 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.8...v0.0.9>`__ - 2022-03-30
----------------------------------------------------------------------------------------

Added
~~~~~

- Add decorator ``add_docstring`` for adding/modifying docstrings of functions
  and classes.
- Add method ``append`` for the ``BaseOutput`` class.
- Add several metrics computation functions in ``torch_ecg/utils/utils_metrics.py``:
   - ``confusion_matrix``
   - ``ovr_confusion_matrix``
   - ``auc``
   - ``accuracy``
   - ``f_measure``
   - ``QRS_score``
- Add top-level module ``torch_ecg.components``.
- Add classes for metrics computation to the ``torch_ecg.components.metrics`` module.

Changed
~~~~~~~

- ``Dataset`` classes and corresponding config classes are added to the
  ``__init__.py`` file of the ``torch_ecg.databases.dataset`` module
  so that they can be imported directly from the module.
- Logger classes, output classes, and trainer classes are moved to the new
  module ``torch_ecg.components``.
- Callbacks in ``BaseTrainer`` are enhanced, allowing empty monitor, and allowing
  non-positive number of checkpoints to be saved (i.e., no checkpoint is saved).

`0.0.8 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.7...v0.0.8>`__ - 2022-03-29
----------------------------------------------------------------------------------------

Fixed
~~~~~

- Bugs in extracting compressed files in the ``http_get`` function
  of the ``utils.download`` module.

Security
~~~~~~~~

`0.0.7 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.6...v0.0.7>`__ - 2022-03-28
----------------------------------------------------------------------------------------

Fixed
~~~~~

- Import errors for early versions of pytorch.
- Cached table of PhysioNet databases is added as ``package_data`` in
  ``setup.py`` to avoid the error of missing the table file when
  installing the package.

Security
~~~~~~~~

`0.0.6 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.5...v0.0.6>`__ - 2022-03-28
----------------------------------------------------------------------------------------

Added
~~~~~

- Add methods ``__len__`` and ``__getitem__`` for the base class
  ``torch_ecg.databases.base._DataBase``.

Changed
~~~~~~~

- The base class of ``CPSC2021`` is changed from ``CPSCDataBase`` to
  ``PhysioNetDataBase``.
- Function ``compute_output_shape`` is enhanced to support different
  paddings in two ends of the input signal.
- ``README`` is updated.
- Docstrings of many classes and functions are updated.
- ``black`` is used for code formatting.

`0.0.5 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.4...v0.0.5>`__ - 2022-03-27
----------------------------------------------------------------------------------------

Added
~~~~~

- Add cached table of PhysioNet databases as a data file
  stored in the package.
- Add ``requests`` as a dependency in the ``requirements.txt`` file.

Changed
~~~~~~~

- An optional argument ``btype`` is added to the function
  ``butter_bandpass_filter`` to specify the type of the filter:
  ``"lohi"``, ``"hilo"``.
- A ``compressed`` argument is added to the ``download`` method of the
  ``PhysioNetDataBase`` class to specify whether to download the
  compressed version of the database.

Fixed
~~~~~

- Fix bugs in the function ``preprocess_multi_lead_signal``.

`0.0.4 <https://github.com/DeepPSP/torch_ecg/compare/v0.0.2...v0.0.4>`__ - 2022-03-26
----------------------------------------------------------------------------------------

Added
~~~~~

- Add ``ReprMixin`` class for better representation of the classes
  (e.g., models, preprocessors, database readers, etc.).
- Added model_dir to default config.
- Add ``Dataset`` classes for generating input data for the models:
   - ``CINC2020``
   - ``CINC2021``
   - ``CPSC2019``
   - ``CPSC2021``
   - ``LUDB``
- Add ``sample-data`` directory for storing sample data for testing.
- Add ``url`` property to the database classes.
- Add utility functions for the computation of metrics.
- Add ``BeatAnn`` class for better annotation of ECG beats.
- Add download utility functions.
- Add ``Output`` classes for the models. The output classes are used to
  store the output of the models and provide methods for post-processing.

Changed
~~~~~~~

- Manipulation of custom preprocessor classes is enhanced.
- ``SizeMixin`` class is improved for better computation of the sizes of the models.
- Replace ``os`` with ``pathlib``, which is more flexible for path operations.
- Several database reader classes are updated: mitdb, ltafdb.
- Improve ``PhysioNetDataBase`` by using wfdb built-in methods of
  getting database version string and downloading the database.
- Update the ``README`` file.

Removed
~~~~~~~

- Unnecessary imports are removed.

Fixed
~~~~~

- Fix bugs in the ``flush`` method of the ``TxtLogger``.

0.0.3 - 2022-03-24 [YANKED]
-----------------------------

This release was yanked.

`0.0.2 <https://github.com/DeepPSP/torch_ecg/releases/tag/v0.0.2>`__ - 2022-03-04
----------------------------------------------------------------------------------------

Added
~~~~~

- Add ``Preprocessor`` classes for ECG data preprocessing (ref.
  ``torch_ecg.preprocessors``).
- Add ``Augmenter`` classes for ECG data augmentation (ref.
  ``torch_ecg.augmenters``).
- Add database reader classes for reading ECG data from different
  sources (ref. ``torch_ecg.databases``).
- Add model classes for ECG signal analysis, including classification,
  segmentation (R-peak detection, wave delineation, etc., ref.
  ``torch_ecg.models``).
- Add several benchmark studies for ECG signal analysis tasks:

   - CinC2020, multi-label classification.
   - CinC2021, multi-label classification.
   - CPSC2019, QRS detection.
   - CPSC2020, single-label classification.
   - CPSC2021, single-label classification.
   - LUDB, wave delineation.

  ref. the ``benchmarks`` directory of the project.
- Add documentation for the project (ref. ``docs`` directory).
- Add CodeQL action for security analysis (ref. ``.github/workflows``).
- Add unit tests for the project (ref. ``test`` directory).

0.0.1 - 2022-03-03 [YANKED]
-----------------------------

This release was yanked.
