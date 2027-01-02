# Self-Supervised Learning (SSL)

This module is the home for self-supervised representation learning (SSL) in `torch-ecg`. Its goal is to provide `pip`-installable, reproducible ECG SSL methods that share the same registries, augmenters, trainer, and `safetensors` checkpoint pipeline as the supervised models in `torch-ecg`.

> **Roadmap**: The authoritative implementation plan, prerequisites, and milestones for this module live in the repository root [`ROADMAP.md`](../../ROADMAP.md) (Milestones 1–3). Do not maintain a separate roadmap here.

## Landscape of ECG SSL Paradigms

ECG self-supervised learning spans three broad families, moving from early representation methods (2018–2023) to large-scale foundation models and compact efficient encoders (2024–2026):

| Family | Representative Works | Typical Backbones | Core Objective |
| :--- | :--- | :--- | :--- |
| **Masked / Generative Modeling** | ST-MEM (ICLR 2024), MaeFE, HuBERT-ECG (2024–2026), ECGFounder (NEJM AI 2025) | ViT / Transformer | Reconstruct masked time × lead patches or predict discrete acoustic/waveform cluster targets. |
| **Contrastive & Joint-Embedding** | CPC (2018), CLOCS (ICML 2021), CMSC, TS2Vec (AAAI 2022), ECG-FM (JAMIA Open 2025), ECG-JEPA (2024), xECG (SimDINOv2, 2025), DeepECG-SSL (EHJ 2026) | CNN, Transformer, SSM, xLSTM | Align patient/lead/temporal views or predict latent representations without pixel-level reconstruction. |
| **Cross-Domain & Multimodal** | TF-C (NeurIPS 2022), MERL (ICML 2024), ESI (TMLR 2024), HeartLang (ICLR 2025) | Hybrid / Multimodal | Align time–frequency views or pair ECG waveforms with clinical text reports and structured medical knowledge. |

Recent multi-dataset benchmarks (*OpenECG*, 2025; *Reality Check*, ICLR 2026; *BenchECG*, 2025) highlight three practical takeaways that guide `torch-ecg`'s design:

1. **MAE and BYOL consistently outperform vanilla SimCLR** on large-scale ECG pretraining.
2. **SSL yields its clearest gains in low-label regimes** (3–9× label efficiency and rare/biomarker tasks), while well-tuned supervised architectures remain competitive when abundant labels are available.
3. **Architecture matters as much as parameter scale**: compact sequence models (such as SSMs and xLSTM hybrids) achieve top benchmark performance with far lower compute and CPU inference latency than 100M+ parameter ViTs.

## Planned Module Scope

Planned implementation order is tracked in [`ROADMAP.md`](../../ROADMAP.md):

1. **Prerequisites (Milestone 1 / `0.0.35`)**: Modernized `BaseTrainer` (AMP, gradient accumulation/clipping, resumable checkpoints, unlabeled batches), dimension-agnostic/unlabeled augmenters, and `PTBXLDataset` with the JBHI 2021 evaluation protocol.
2. **Phase 1 Core (Milestone 2 / `0.0.36`)**: Registered 1D/2D-patch ViT backbone, `SSL` registry, `BaseMaskedAutoencoder` and `BaseContrastiveLearner` in `ssl/base.py`, spatio-temporal `PatchMasking` (coexisting with signal-level `RandomMasking`), **MAE** (primary) + **BYOL** (baseline) on PTB-XL, and downstream linear-probe / fine-tuning APIs.
3. **Phase 2 Expansion (Milestone 3 / `0.1.0`)**: Additional SSL methods (CPC, JEPA), compact efficient sequence backbones, `torch_ecg/export/` ONNX/quantization support, compatibility loaders for selected open-licensed external FMs (evaluated under third-party protocols such as BenchECG), and high-throughput CODE-15% / MIMIC-IV-ECG pretraining pipelines.
