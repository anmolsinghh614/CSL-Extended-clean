# Memory-Conditioned Diffusion Model for Long-Tail Hallucination

<p align="center">
  <b>Improving Tail Class Accuracy via Memory-Guided Synthetic Data Generation</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/pytorch-1.12+-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/CIFAR--10-LT-orange.svg" alt="CIFAR-10-LT">
</p>

---

## Overview

Deep learning models struggle on **long-tailed datasets** where a few "head" classes dominate the training data while many "tail" classes have very few samples. This leads to models that predict head classes well but fail on rare tail classes.

This framework tackles this problem through a **6-step iterative pipeline** that:
1. Detects underperforming tail classes automatically using a Memory Bank
2. Generates high-quality synthetic data for those classes using two complementary methods
3. Fine-tunes the model on combined real + synthetic data to boost tail class accuracy

The key innovation is using **both image-space generation** (Stable Diffusion) and **feature-space generation** (DDPM) simultaneously — the former provides visual diversity while the latter generates features directly in the model's latent space, bypassing image quality limitations.

---

## Key Features

| Feature | Description |
|---------|-------------|
| **LDAL base loss** | Learning-Dynamics Aware Loss (arXiv 2607.25830), the default; legacy CSL loss via `--loss csl` |
| **Anchor-set regulariser** | Stores the base model's correct predictions and keeps them fixed while synthetic data fixes the rest |
| **Memory Bank** | EMA prototypes + Reservoir sampling to track evolving class representations |
| **Feature-Space DDPM** | Generates ResNet penultimate-layer feature vectors directly — no image generation needed |
| **Visual Exemplar Prompting** | BLIP captioning + CLIP similarity to create accurate Stable Diffusion prompts |
| **Homogeneous Batch Sampling** | Custom sampler ensuring batches contain either images (4D) or features (2D), never mixed |
| **Iterative Self-Improvement** | Closed-loop pipeline: train → evaluate → generate → retrain until convergence |
| **Multi-Dataset Support** | CIFAR-10-LT, CIFAR-100-LT, Tiny ImageNet, ImageNet-LT, iNaturalist |

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR PIPELINE                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1: Create Imbalanced Dataset                                  │
│  ┌─────────────────────────────────────────────┐                    │
│  │ CIFAR-10 (50K) ──→ Exponential decay ──→ Long-tail version     │
│  │ Class 0: 5000 samples ... Class 9: 50 samples (ratio=100)      │
│  └─────────────────────────────────────────────┘                    │
│                          │                                          │
│  Step 2: Train with Memory Bank + LDAL Loss                         │
│  ┌─────────────────────────────────────────────┐                    │
│  │ ResNet-32 ──→ LDAL Loss (CE + learning-dynamics penalty)       │
│  │ Memory Bank fills with EMA prototypes + reservoir exemplars    │
│  │ Automatically identifies tail classes (bottom 30%)             │
│  └─────────────────────────────────────────────┘                    │
│                          │                                          │
│  ┌──────── Iterative Improvement Loop (3 rounds) ────────┐         │
│  │                                                        │         │
│  │  Step 3: Generate Prompts (BLIP + CLIP)               │         │
│  │  ┌──────────────────────────────────────────┐         │         │
│  │  │ Memory exemplars → BLIP captions                  │         │
│  │  │ → CLIP-filtered → SD prompts per tail class       │         │
│  │  └──────────────────────────────────────────┘         │         │
│  │                     │                                  │         │
│  │  Step 4: Generate Images (Stable Diffusion)           │         │
│  │  ┌──────────────────────────────────────────┐         │         │
│  │  │ Prompts → SD v1.5 → 512×512 images                │         │
│  │  │ (resized to 32×32 during feature extraction)       │         │
│  │  └──────────────────────────────────────────┘         │         │
│  │                     │                                  │         │
│  │  Step 5: Extract Features + Train DDPM                │         │
│  │  ┌──────────────────────────────────────────┐         │         │
│  │  │ SD images → ResNet → backbone features            │         │
│  │  │ Real features → Train DDPM → Generate more        │         │
│  │  │ Combine: SD features + DDPM features              │         │
│  │  └──────────────────────────────────────────┘         │         │
│  │                     │                                  │         │
│  │  Step 6: Fine-tune with Synthetic Data                │         │
│  │  ┌──────────────────────────────────────────┐         │         │
│  │  │ Real images + Synthetic features → Classifier     │         │
│  │  │ Homogeneous batches (images OR features)          │         │
│  │  │ Balanced softmax + anchor KL on M1-correct samples│         │
│  │  └──────────────────────────────────────────┘         │         │
│  │                                                        │         │
│  └────────────────────────────────────────────────────────┘         │
│                                                                     │
│  Final Report: Per-class accuracy, tail improvements, plots         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended, 6GB+ VRAM)
- ~5GB disk space for Stable Diffusion model weights (downloaded automatically)

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/memory-conditioned-diffusion.git
cd memory-conditioned-diffusion

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.\.venv\Scripts\activate
# Activate (Linux/Mac)
source .venv/bin/activate

# Install PyTorch (select your CUDA version from https://pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `torch`, `torchvision` | Deep learning framework, ResNet models, CIFAR-10 dataset |
| `diffusers` | Stable Diffusion pipeline |
| `transformers` | BLIP captioning, CLIP embeddings |
| `accelerate` | Efficient model loading |
| `numpy` | Numerical operations |
| `matplotlib`, `seaborn` | Visualization and plots |
| `tqdm` | Progress bars |
| `Pillow` | Image I/O |

---

## Quick Start

### Run a Quick Test

Verify the pipeline works end-to-end with minimal resources (3+3 epochs, CIFAR-10 at
imbalance 10, no Stable Diffusion):

```bash
python run.py test
python run.py test --set training.anchor_scope=none --set training.synthetic_loss=ce   # old behaviour
python run.py test --baseline-only                                                     # steps 1-2 only
```

`--set section.key=value` overrides any config value (repeatable) for `test`, `full` and `custom`.

### Run Full Training (Recommended)

Execute the complete pipeline with optimized hyperparameters:

```bash
python run.py full
```

**Default settings** (CIFAR benchmark protocol):
| Parameter | Value | Description |
|-----------|-------|-------------|
| Imbalance Ratio | 100 | Standard CIFAR-LT setting |
| Base loss | LDAL, alpha = 1.0, tau = 5.0 | alpha as in the LDAL paper (Sec. II-D, Table VIII) |
| Initial Epochs | 200 | SGD lr 0.1, decay x0.01 at 160/180 |
| Synthetic Epochs | 25 | Classifier retraining with augmented data |
| Synthetic loss | balanced softmax | `training.synthetic_loss`: `balanced_softmax` / `ldal` / `ce` |
| Anchor scope | head_and_correct_tail | `training.anchor_scope`: `none` / `head` / `head_and_correct_tail` |
| DDPM Hidden Dim | 1024 | Width of the denoiser MLP |
| DDPM Training Steps | 10,000 | Feature generation quality |
| Features per Class | 300 | Synthetic features per tail class |
| Improvement Rounds | 3 | Iterative generate-retrain cycles |

### Custom Configuration

```bash
python run.py custom --imbalance 20 --epochs 40 --synthetic-epochs 10 --rounds 2 --ddpm
```

### Benchmarks (Multiple Datasets)

```bash
python run.py benchmark --datasets cifar10 cifar100
```

### Multi-Seed Comparison Table

Runs one benchmark over several seeds and reports mean accuracy, standard deviation and a 95%
confidence interval, which is the format published long-tail results are quoted in.

```bash
python run_table.py --check                                  # which datasets are runnable
python run_table.py --dataset cifar10  --imbalance 100       # 5 seeds
python run_table.py --dataset cifar100 --imbalance 100 --prompts 10 --images 2
python run_table.py --dataset cifar10  --seeds 3 --no-stable-diffusion   # fast iteration
python run_table.py --dataset cifar10  --imbalance 100 --baseline-only   # LDAL alone, same split/seeds
python run_table.py --dataset cifar100 --imbalance 100 --arch ResNet56   # deeper backbone
python run_table.py --dataset cifar10  --imbalance 100 --set training.csl_refine=false  # ablation
```

`--set section.key=value` (repeatable) overrides any config value for every seed. `table.json`
and `table.md` record the backbone, mode (`full_pipeline` / `baseline_only`), the overrides,
the selected logit-adjustment tau and, per round, the epoch each phase's gate accepted
(`accepted_epochs`: `phase_a` / `phase_b`, -1 = start model kept, null = phase not run).

`--baseline-only` runs steps 1-2 (plain LDAL, no generation) and writes the same report
format, so the baseline is reproduced under exactly the same split, backbone, seeds and
evaluation protocol as the full pipeline. Backbones: `ResNet32` (default for CIFAR),
`ResNet56`, `ResNet110` (deeper CIFAR ResNets, 64-dim features), `ResNet34`, `ResNet50`,
`ResNet101`, `ResNeXt50` (ImageNet-style, CIFAR stem at 32x32).

Each seed runs as its own process and writes to `table_results/<dataset>_ir<N>_<stamp>/`,
alongside a `table.json` and a `table.md` ready to paste into a report. A seed that crashes
does not abort the sweep; the statistics then cover only the seeds that finished, and say so.

### Other Commands

```bash
python run.py status   # Show training progress and latest results
python run.py clean    # Remove all generated outputs (checkpoints, images, logs)
```

---

## Project Structure

```
.
├── run.py                              # CLI entry point
├── orchestrator.py                     # Main 6-step pipeline controller
├── requirements.txt                    # Python dependencies
├── README.md
│
├── models/
│   ├── __init__.py
│   ├── resnet.py                       # ResNet-18/32/56/110 (CIFAR), 34/50/101
│   └── resnext.py                      # ResNeXt-50/101
│
├── utils/
│   ├── __init__.py
│   ├── ldal_loss.py                    # Learning-Dynamics Aware Loss (default)
│   ├── csl_loss.py                     # Legacy Class-Sensitive Learning loss
│   ├── memory_bank.py                  # EMA prototypes + Reservoir sampling
│   ├── memory_manager.py              # Memory-model integration layer
│   ├── visual_exemplar_prompt_generator.py  # BLIP+CLIP prompt generation
│   ├── feature_to_text.py             # Feature → text description mapping
│   ├── image_diffusion_pipeline.py    # Image diffusion utilities
│   ├── synthetic_training_integration.py   # Synthetic data integration
│   ├── option3version2.py             # Option 3 prompt generator v2
│   └── plot_utils.py                  # Loss/accuracy plotting
│
├── phase3_feature_ddpm.py             # Feature-space DDPM model
├── train_feature_ddpm.py              # DDPM training and feature extraction
├── hybrid_synthetic_pipeline.py       # Hybrid real+synthetic feature pipeline
├── option3_image_generator.py         # Stable Diffusion image generation
├── generate_cifar10_images.py         # CIFAR-10 standalone image generator
├── generate_images.py                 # General image generation script
│
├── dataset_configs.py                 # Dataset configuration registry
├── benchmark_runner.py                # Multi-dataset benchmark runner
│
└── dataloaders/
    ├── __init__.py
    ├── cifar_100_loader.py            # CIFAR-100-LT loader
    ├── tiny_imagenet_loader.py        # Tiny ImageNet loader
    ├── imagenet_lt_loader.py          # ImageNet-LT loader
    ├── inaturalist_loader.py          # iNaturalist loader
    ├── ImageNet_LT/                   # ImageNet-LT metadata
    └── Inaturalist18/                 # iNaturalist metadata
```

---

## How It Works

### Base loss: LDAL (default)

Step 2 trains with the Learning-Dynamics Aware Loss (Shinde et al., arXiv 2607.25830):
cross-entropy plus a penalty on each class's soft prediction count, weighted by a dynamic
class importance (capped at `ldal_tau` = 5) and an inter-epoch regulariser of strength
`ldal_alpha`. alpha is 1.0, the value the paper uses in all experiments (2.0, the author
code's default, scores 78.50 vs 80.19 on CIFAR-10-LT and 46.48 vs 49.79 on CIFAR-100-LT).

### Legacy: Class-Sensitive Learning (CSL) Loss (`--loss csl`)

The CSL loss extends standard Cross-Entropy with an auxiliary focal-style penalty that:
- Applies **3× higher weight** to tail class samples
- Uses **adaptive weighting** — increases the push if a tail class's predictions are declining
- Includes **inverse-frequency class balancing** in the CE component

```python
# From utils/csl_loss.py
total_loss = cross_entropy_loss + additional_term
# where additional_term = focal_weight * (-log(p_correct)) * sample_weight * 0.1
```

### Memory Bank

Each class maintains:
- **EMA Prototype**: Running average of all features seen for that class
- **Reservoir Buffer**: Fixed-capacity buffer of diverse exemplar features (256 per class)
- **Tail Classification**: Dynamic head/medium/tail labeling based on frequency percentiles

### Feature-Space DDPM

Instead of generating images, the DDPM generates **penultimate-layer feature vectors** directly in ResNet's embedding space (64-dim for the CIFAR ResNet-32):
- Uses cosine noise schedule (better than linear for features)
- Class-conditioned generation via learned class embeddings
- Supports fast DDIM sampling for inference

### Synthetic feature filtering

Both Stable-Diffusion image features and DDPM samples are filtered relative to the class's
own real data: a sample is kept if its cosine to the class prototype is at least the q-th
quantile (default 0.05) of the cosines of the class's REAL training features
(`generation.min_image_feature_quantile`, `ddpm.min_confidence_quantile`). If that keeps
fewer than a floor fraction (default 25%: `generation.min_image_keep_fraction` of the
generated images, `ddpm.min_keep_fraction` of the class's DDPM budget), the top-ranked
samples by cosine are kept up to the floor instead, and the log says so. The old absolute
threshold on (cos+1)/2 kept almost everything, because post-ReLU features always have
cos >= 0. DDPM still oversamples and keeps the top-k before this filter. Synthetic features
never enter the memory bank, so its prototypes stay real-data-only.

### Synthetic stage (step 6): two phases per round

The model entering round 1 is the **val-best base checkpoint** from step 2
(`training.restore_best_base`, default on): step 2 keeps the epoch with the best validation
accuracy and restores it before the baseline is recorded, so `--baseline-only` and the full
pipeline's "before synthesis" numbers report the same model.

Each round then runs the professor's order: generate for tail -> inference -> val -> CSL.

- **Phase A, generation fit.** The classifier (backbone frozen) is retrained on real +
  synthetic features with the loss and anchors below, gated against the round's start model.
  The accepted model is M1 (or the start model, if no epoch passes).
- **Phase B, CSL refinement** (`training.csl_refine`, default on). From M1, a *new* anchor set
  of M1's correct predictions is saved to `checkpoints/anchor_set_round{r}_csl.pt`, and the
  classifier is fine-tuned with a fresh LDAL loss (alpha 1.0, targets = tail + medium classes)
  plus the same anchor KL + margin terms, for `training.csl_refine_epochs` (10) epochs at
  `training.csl_refine_lr_scale` (0.01) times the base LR. The same gate is applied against
  M1; if nothing passes, M1 is kept. This is "train CSL without reducing tail (or head)
  performance".

Each round summary records `phase_a` and `phase_b` separately (val and test at the phase end,
head flip rate/count, accepted epoch or -1, per-epoch log), and the console prints a per-round
table. The details below apply to both phases.

- **Loss** (`training.synthetic_loss`): `balanced_softmax` (default) adds log(class count of
  the augmented set) to the logits before cross-entropy (Ren et al., 2020); the augmented set
  is still heavily imbalanced, and plain `ce` (the old behaviour) drags the classifier back to
  the head prior. `ldal` uses a fresh LDAL instance. `training.synthetic_sampler` can be
  `class_balanced` instead of `random`; it is off by default because combining it with
  balanced softmax corrects for the prior twice.
- **Anchor set** ("store the correct predictions"): before any update, M1 is run once over the
  real training features, and every sample it classifies correctly is stored (index, label,
  logits, top-1 margin) in `checkpoints/anchor_set_round{r}.pt`. During retraining those
  samples get an extra term
  `anchor_lambda * T^2 * KL(softmax(z_M1/T) || softmax(z/T)) + anchor_margin_lambda * relu(m - margin)`
  (T = `anchor_temperature` = 2, m = `anchor_margin` = 0, so the hinge only fires when a
  prediction flips). This is the "y_i - y'_i = 0 for head classes, don't reduce tail"
  constraint as a regulariser. `anchor_scope`: `head` anchors only head-class samples,
  `head_and_correct_tail` (default) anchors every correct sample, `none` disables it. Only on
  the precomputed-feature path (the default).
- **Acceptance gate** (validation only): an epoch is kept if val overall improves AND val tail
  >= M1's AND val head accuracy >= M1's AND the head flip rate (share of M1-correct head val
  samples M2 gets wrong, the y_i - y'_i = 0 metric) <= `max_head_flip_rate` (3%). Otherwise
  the stage returns M1 unchanged. 1% would be too strict: CIFAR-10 has only ~114 M1-correct
  head val samples, so 1% allows ~1 flip. Each round's summary records the per-epoch flip
  rate, flip count and tail change.
- **Logit adjustment**: after the last round, tau in {0, 0.25, ..., 2.0} is chosen on
  validation (`outputs - tau * log prior`, prior = real class counts) and test is reported
  with it (`logit_adjustment_tau_selected`). An explicit `training.logit_adjustment_tau > 0`
  overrides the search.

### Synthetic Data Integration (hybrid path)

With `freeze_backbone_in_synthetic: False`, step 6 uses a **homogeneous batch sampler** that
creates batches containing either:
- **Image batches** → processed through full ResNet backbone
- **Feature batches** → fed directly to the classifier head (`model.fc`)

This avoids dimension mismatches from mixing 4D image tensors with 2D feature vectors.

---

## Output & Results

After a full run, check the `results/` directory:

| File | Contents |
|------|----------|
| `final_report_<timestamp>.json` | Per-class accuracy, tail improvements, synthetic sample counts |
| `results_visualization_<timestamp>.png` | 4-panel plot: loss curve, accuracy, tail evolution, class distribution |
| `tail_analysis_<timestamp>.json` | Detailed tail class analysis |

The final report shows tail class improvements like:
```
Tail Class Improvements:
  truck:  45.20% → 67.80% (+22.60%)
  ship:   52.10% → 71.30% (+19.20%)
  horse:  48.90% → 65.40% (+16.50%)
```

### Evaluation protocol

Every model-selection decision is made on a **validation** split; the **test** split is only
ever reported. That covers the best base checkpoint, the best synthetic epoch, early stopping
and restore, the per-round early-stop threshold, the head-flip gate, which classes round 2+
targets, and the logit-adjustment tau. Test is evaluated only once per stage, on the model
that stage returns (end of base training, end of each synthetic round, and the final
logit-adjustment comparison); nothing branches on it.

| Dataset | Validation (selection) | Test (reported) |
|---------|------------------------|-----------------|
| CIFAR-10/100-LT | Balanced, 50/class (CIFAR-10) or 20/class (CIFAR-100), drawn from CIFAR training images the LT subset did not use (`dataset.val_per_class`) | CIFAR test set |
| ImageNet-LT | Official `ImageNet_LT_val.txt` (20/class) | `ImageNet_LT_test.txt` |
| iNaturalist-2018 | 1 image/class held out of train, for classes with ≥10 train images | Official `val` (the published eval split) |

The CIFAR validation set is not split off the long-tailed training set: at imbalance 100 the
CIFAR-100 tail classes have only 5 images, so that would strip the classes the method targets.
The one exception is class 0, which the LT profile keeps in full and so has no unused images:
its validation images come out of its training images (CIFAR-10 5000→4950, CIFAR-100 500→480,
so the effective imbalance ratio is 99 / 96 instead of 100). The loader refuses to take more
than 10% of any class this way, so tail classes never lose training images.

In `final_report_*.json`, `summary` and `metrics.final_accuracies` are **test** numbers for
the val-selected model with the val-selected logit adjustment; `summary_no_la` and
`metrics.final_accuracies_no_la` are the same at tau = 0, and `improvements` compares per-class
test accuracy before/after at tau = 0 (with `final_la` alongside). `summary_val` and
`metrics.final_val_accuracies` hold the validation numbers the choices were made on.
`mode` is `full_pipeline` or `baseline_only`. `round_summaries` keep validation deltas at the
top level (they drive early stopping) with the test equivalents under `test`. In
`benchmark_runner.py`, `best_accuracy` is test accuracy at the epoch with the best validation
accuracy (Tiny-ImageNet has no separate test split and is flagged as such).

---

## Supported Datasets

| Dataset | Classes | Image Size | Backbone | Loader |
|---------|---------|-----------|----------|--------|
| CIFAR-10-LT | 10 | 32×32 | ResNet-32 | `dataloaders/cifar_lt_loader.py` |
| CIFAR-100-LT | 100 | 32×32 | ResNet-32 | `dataloaders/cifar_lt_loader.py` |
| Tiny ImageNet | 200 | 64×64 | ResNet-18 | `dataloaders/tiny_imagenet_loader.py` |
| ImageNet-LT | 1000 | 224×224 | ResNet-50 | `dataloaders/imagenet_lt_loader.py` |
| iNaturalist 2018 | 8142 | 224×224 | ResNet-50 | `dataloaders/inaturalist_loader.py` |

Both CIFAR benchmarks go through the same loader, which reproduces the long-tail profile the
published results are reported against: `n_k = n_max · ratio^(−k/(C−1))`, so class 0 keeps all
its images and the last class keeps `1/ratio` of them. At the standard `--imbalance 100` that
is 5000→50 images per class for CIFAR-10-LT (12,406 total) and 500→5 for CIFAR-100-LT (10,847
total). `subset_seed` fixes which images each class keeps so a run can be repeated exactly.

`ResNet-32` here means the CIFAR ResNet of He et al. — three stages of five basic blocks at
16/32/64 channels, ~0.46M parameters, 64-dim features — which is the backbone the
CIFAR-10-LT and CIFAR-100-LT literature reports against. It is a different network from a
torchvision ResNet with a CIFAR stem; that one is available as `--arch ResNet34` (~21M
parameters, 512-dim features) but its accuracies are not comparable to published numbers.
The CIFAR runs also match the standard optimizer protocol: 200 epochs of SGD from learning
rate 0.1, decayed by 0.01 at epochs 160 and 180, momentum 0.9, weight decay 2e-4.

```bash
python run.py custom --dataset cifar100 --imbalance 100
```

Selecting a dataset sets the class count for you, so the model can never be built with a
label count that disagrees with the data.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| **CUDA Out of Memory** | Reduce `batch_size` in config, or use `run.py test` for lighter settings |
| **Stable Diffusion download fails** | Ensure internet connection; model is ~5GB on first run. Stable Diffusion, CLIP and BLIP are now loaded in a preflight *before* base training starts, so a missing download stops the run immediately instead of after the 200 epochs. If the log says `could not load CLIP/BLIP`, prompts silently fall back to class-name templates: fix the install/network and rerun. |
| **Feature dimension mismatch** | `feature_dim` is taken from the backbone at build time (64 for ResNet32/56/110, 512 for ResNet34, 2048 for ResNet50/101 and ResNeXt50) |
| **Process killed silently** | OOM killer; monitor RAM usage, reduce `num_workers` |
| **Low improvement on tail classes** | Enable DDPM (`--ddpm`), increase `features_per_class`, or try lower `imbalance_ratio` |

---

## Citation

If you use this framework in your research, please cite:

```bibtex
@article{csl-memory-diffusion,
  title={Memory-Conditioned Diffusion Model for Improving Long-Tail Recognition},
  year={2026},
  note={B.Tech Thesis Project}
}
```

---

## License

This project is released for academic and research purposes.
