# Torch-ECG Roadmap

This document is the single authoritative technical roadmap for `torch-ecg` (baseline: `v0.0.34`, January 2027). It consolidates architectural modernization, training and evaluation infrastructure, modern sequence backbones, self-supervised learning (SSL), and deployment export into a unified milestone plan.

---

## 1. Project Positioning & Non-Goals

**Positioning**: `torch-ecg` aims to be a `pip`-installable, well-tested PyTorch library for ECG deep learning and self-supervised representation learning, combining domain-specific data readers, GPU-native preprocessing and augmentations, registered model building blocks, reproducible challenge benchmarks, and versioned pretrained checkpoints within one unified training pipeline.

**Explicit Non-Goals**:

1. **No new large-scale proprietary ECG foundation model**: Multi-million-ECG foundation models already exist in the literature (e.g., HuBERT-ECG, ECGFounder, ECG-FM, DeepECG-SSL). `torch-ecg` focuses on reproducible, modular SSL methods and compact-to-mid-scale pretrained baselines rather than competing on raw pretraining scale.
2. **No standalone cross-FM benchmarking harness**: Standardized multi-dataset foundation-model evaluation harnesses already exist (e.g., *Reality Check*, ICLR 2026; *BenchECG*). `torch-ecg` validates loading/inference compatibility with selected public checkpoints and evaluates its own SSL models under established external protocols rather than reinventing another global leaderboard harness.
3. **No `torch.nn.Lazy*` modules in core models**: Lazy layers (`nn.LazyLinear`, `nn.LazyConv1d`) were previously proposed to reduce channel configuration boilerplate, but they leave weights as `UninitializedParameter` until a dummy forward pass, conflicting with `SizeMixin`, static `compute_features_output_shape()`, `torch.compile`, `DistributedDataParallel`, ONNX export, and `safetensors` checkpoint loading. Static shape inference via `compute_features_output_shape()` remains the standard contract.

---

## 2. Completed Foundations (`<= 0.0.34`)

The architectural foundations below are complete and shipped:

- **Registry Pattern** (PR #29): Unified `Registry.build(name, **kwargs)` construction across `MODELS`, `BACKBONES`, `ATTN_LAYERS` (`models/registry.py`), `OPTIMIZERS`, `SCHEDULERS`, `LOSSES` (`components/registry.py`), `PREPROCESSORS` (`preprocessors/registry.py`), and `AUGMENTERS` (`augmenters/registry.py`), with misspelling diagnostics in config managers (PR #121, #123).
- **Standardized Backbone API** (PR #30): All 8 shipped CNN backbones (`ResNet`, `VGG16`, `DenseNet`, `MobileNetV1/V2/V3`, `MultiScopicCNN`, `RegNet`, `Xception`) implement `forward_features(x)` and static `compute_features_output_shape(seq_len, batch_size)`.
- **GPU-Native Preprocessing**: Pure-PyTorch `BandPass` (zero-phase FFT) and `BaselineRemove` (dual `avg_pool1d`) in `utils/utils_signal_t.py`, with arbitrary leading batch dimensions (`..., n_leads, siglen`); NumPy `_preprocessors` retained for offline/non-PyTorch preparation.
- **Modern Dependency & Runtime Hygiene**: Python `>= 3.11` (tested through 3.14), Pandas 3.0+ compatibility (no upper bound, Arrow-backed strings verified), `wfdb >= 7.0.0` header compatibility, lazy imports for `biosppy` and `matplotlib`, and import-time side-effect removal.
- **Reproducible Benchmarks, Documentation & Release Pipeline**: All 8 challenge benchmarks under `benchmarks/` updated to current APIs with `--smoke` mode; multi-version Sphinx documentation with executable `sphinx-gallery` examples; Trusted Publishing (OIDC) PyPI and automated GitHub Release workflow.

---

## 3. Milestone 1 (`0.0.35`) — Modern Training & Evaluation Core

This milestone removes the core engineering bottlenecks shared by both supervised training and SSL pretraining.

### 3.1 Modernize `BaseTrainer` (`torch_ecg/components/trainer.py`)

- **Mixed precision & optimization stability**: Add optional AMP (`bf16` / `fp16` with `GradScaler`), gradient accumulation, and gradient norm clipping (`clip_grad_norm_`).
- **Scaling & compilation**: Support `DistributedDataParallel` (replacing the legacy `DataParallel`-only path) and opt-in `torch.compile`.
- **Separate inference weights from resumable checkpoints**: Keep `.safetensors` + JSON config for portable weight distribution, and add a dedicated resumable training state format (model, optimizer, scheduler, scaler, RNG, epoch, and early-stopping states) so `BaseTrainer.resume_from_checkpoint()` works end to end instead of raising `NotImplementedError`.
- **Unlabeled & multi-view training contract**: Relax the hard assumption that every batch is `(signals, labels, *extra_tensors)` and that `train_config` always contains `"classes"`, enabling SSL pretraining subclasses to reuse `BaseTrainer` cleanly.

### 3.2 Complete Preprocessor & Augmenter Modernization

- **Dimension-agnostic & unlabeled augmenters**: Extend `Augmenter` subclasses and `AugmenterManager` to handle arbitrary leading dimensions (`..., n_leads, siglen`) and `label=None` cleanly (required for SSL view generation).
- **RNG consistency**: Switch `PreprocManager(random=True)` from Python's global `random.sample` to `DEFAULTS.RNG` to match `AugmenterManager`.
- **Keep `forward` contracts distinct**: `PreprocManager` (`sig -> sig`) and `AugmenterManager` (`(sig, label, *extra) -> tuple`) intentionally keep separate `forward` signatures while continuing to share config-building and validation helpers (`build_from_config`, `misspellings_of`).

### 3.3 `PTBXLDataset` & JBHI 2021 Standard Protocol

- Add `torch_ecg/databases/datasets/ptbxl/` built on the existing `PTBXL` reader (`torch_ecg/databases/physionet_databases/ptb_xl.py`).
- Provide out-of-the-box splits and evaluation following Strodthoff et al. (*IEEE JBHI*, 2021): folds 1–8 train, fold 9 validation, fold 10 test, 5 diagnostic superclasses, macro AUROC, and linear-probe / fine-tuning evaluation hooks.

---

## 4. Milestone 2 (`0.0.36`) — Modern Backbones & ECG SSL (Phase 1)

With the trainer, augmenters, and PTB-XL protocol in place, this milestone delivers an end-to-end, single-GPU-reproducible ECG SSL stack.

### 4.1 Transformer Backbone (`BACKBONES`)

- Implement and register a 1D / 2D spatio-temporal patch **Vision Transformer (ViT)** backbone (patch embedding + temporal positional embedding + lead embedding) in `torch_ecg/models/transformers/` and `BACKBONES`, implementing `forward_features` and `compute_features_output_shape`. (The existing `Transformer` module is registered in `ATTN_LAYERS` as an attention block, not a standalone backbone.)

### 4.2 Core SSL Framework (`torch_ecg/ssl/`)

- **Registry & base abstractions**: Add the `SSL` registry (aligned with `MODELS` and `BACKBONES`) and implement `BaseMaskedAutoencoder` and `BaseContrastiveLearner` in `torch_ecg/ssl/base.py`, along with a unified downstream fine-tuning / linear-probing adapter API for `torch_ecg.models`.
- **Spatio-temporal patch masking**: Implement a 2D time × lead `PatchMasking` module for MAE-style patch-grid reconstruction, coexisting with the existing signal-level `RandomMasking` augmenter (which remains the signal-domain corruption transform for contrastive views and supervised training).
- **Flagship methods**:
  - **MAE** (ST-MEM-style spatio-temporal masked autoencoder on the ViT backbone) as the primary Phase 1 method.
  - **BYOL** as the secondary non-contrastive baseline (consistent with OpenECG findings that MAE and BYOL outperform SimCLR on large-scale ECG pretraining).
- **Validation criteria**: Single-GPU end-to-end PTB-XL pipeline (`pretrain -> linear probe / fine-tune`) plus label-efficiency sweeps (`1% / 5% / 10% / 25% / 50% / 100%`) reproducing SSL gains in the low-label regime, backed by a CPU smoke test in the core CI lane.

### 4.3 Moody PhysioNet Challenge 2025 Benchmark

- Add `benchmarks/train_crnn_cinc2025/` implementing the George B. Moody PhysioNet Challenge 2025 Chagas disease detection task (CODE-15% + SaMi-Trop + PTB-XL) with the official top-5% true-positive-rate metric ($\alpha = 0.05$) and `--smoke` support, supporting both supervised CNN and SSL-pretrained backbones.

---

## 5. Milestone 3 (`0.1.0`) — Efficient Architectures, Export & Scale

### 5.1 Compact & Efficient Sequence Backbones

- Recent clinical benchmarks (*Reality Check*, ICLR 2026; *BenchECG* / `xECG`, 2025) show that compact, well-inductive sequence architectures (e.g., structured state-space models and recurrent/xLSTM hybrids) rival or outperform much larger foundation models at a fraction of the compute budget.
- Add modern parameter- and latency-efficient ECG backbones (e.g., `ConvNeXt1D` and a compact SSM or xLSTM-class sequence encoder) registered in `BACKBONES`, prioritizing inference speed and low-resource deployment.

### 5.2 Model Export & Quantization (`torch_ecg/export/`)

- Replace the current `torch_ecg/export/` placeholder with a working deployment module: ONNX export (with dynamic batch/length axes), dynamic/static post-training quantization, numerical parity checks against PyTorch outputs, and CPU inference latency benchmarks.

### 5.3 Extended SSL Methods & External FM Compatibility

- Expand `torch_ecg/ssl/` with additional paradigms (e.g., CPC, JEPA, and full BYOL configurations).
- Provide lightweight **compatibility loaders** (weight loading, forward pass, feature-shape verification, and export) for selected publicly licensed ECG foundation models—such as ECG-FM (MIT) and HuBERT-ECG (subject to its CC BY-NC terms)—without building an internal comparison harness. Performance comparisons against external FMs should be submitted to third-party protocols such as BenchECG.

### 5.4 Large-Scale Pretraining I/O & Pretrained Weight Distribution

- Add high-throughput readers and streaming/sharded dataset pipelines (HDF5 / memmap) for mid-to-large pretraining corpora: **CODE-15%** (345k exams, CC BY 4.0) and **MIMIC-IV-ECG** (800k records, ODbL, user-supplied local storage; never downloaded in CI).
- Publish reproducible pretrained weights (`.safetensors` + metadata) via GitHub Releases / Hugging Face Hub aligned with package releases.
- Explore multimodal ECG–report alignment prototypes on MIMIC-IV-ECG once single-modality SSL and high-throughput data loading are established.

---

## 6. Deferred, Retained & Retired Items

### Retained as Low-Priority / Deferred (Not Blocking SSL)

- **`HO-ResNet`** (`torch_ecg/models/cnn/ho_resnet.py`: `MidPointResNet`, `RK4ResNet`, `RK8ResNet`): Retained in the repository as deferred research backbones; not a prerequisite for SSL.
- **Generative ECG Models** (`torch_ecg/models/gan/`): Retained as a deferred exploration track (e.g., BeatGAN / generative augmentation); not a prerequisite for SSL.

### Removed from Main Roadmap / Planned for Removal

The unexported legacy stubs below are no longer on the roadmap and are scheduled for cleanup in a dedicated maintenance PR:

- `DarkNet` (`torch_ecg/models/cnn/darknet.py`): Object-detection backbone (`ECG_YOLO_CONFIG` was already removed in `0.0.34`).
- `EfficientNet` / `EfficientNetV2` (`torch_ecg/models/cnn/efficientnet.py`): Unimplemented stub; modern 1D efficiency work moves to Milestone 3 (`ConvNeXt1D` / compact sequence models).
- `ECG_FCN` (`torch_ecg/models/ecg_fcn.py`): Fully commented-out segmentation stub superseded by `ECG_UNet`, `ECG_SUBTRACT_UNET`, and `ECG_SEQ_LAB_NET`.

### Retired Proposals

- **Lazy Modules** (former Architectural Upgrade #3): Retired for core models due to conflicts with static shape inference, `SizeMixin`, `torch.compile`, DDP, ONNX export, and `safetensors` loading (see Section 1).

### Ongoing Maintenance & External Gates

- **CI Runner Migration (`ubuntu-22.04` -> `ubuntu-24.04`)**: In progress (PR #133), ahead of the 2027-04-17 image retirement.
- **Python 3.15 Support**: The 3.15 CI lane is already wired in `.github/workflows/run-pytest.yml` and will activate automatically once `h5py` publishes `cp315` wheels.
- **Pretrained Supervised Weights**: Continue releasing reproducible `safetensors` checkpoints for PhysioNet/CinC and PTB-XL baselines alongside major milestones.
