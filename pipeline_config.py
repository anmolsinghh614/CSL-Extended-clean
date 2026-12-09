"""
Single source of truth for pipeline configuration.

Both `orchestrator.py` and `run.py` build their configs from here so that a tuned
hyperparameter only ever has to be changed in one place. This module deliberately has no
heavy imports so it can be read by tooling without pulling in torch.
"""

import copy


def memory_bank_capacity_for(num_classes, feature_dim, budget_gb=1.5, default=256):
    """
    Reservoir capacity per class that keeps the memory bank inside a RAM budget.

    The reservoir holds up to num_classes x capacity_per_class feature vectors. That is
    harmless on CIFAR-10 with 64-dim features (4MB) but not on iNaturalist-2018, where 8142
    classes of 2048-dim features at the default capacity would reserve roughly 17GB and each
    vector is a separate Python object on top of that.

    The memory bank is this pipeline's own component rather than part of any published
    protocol, so scaling it down is a resource decision and does not affect comparability with
    reported accuracies.
    """
    bytes_per_feature = feature_dim * 4
    affordable = int(budget_gb * (1024 ** 3) / (bytes_per_feature * max(1, num_classes)))
    # Below about 16 exemplars a class the reservoir stops being a useful sample of the
    # distribution, so that is the floor even if it exceeds the budget.
    return max(16, min(default, affordable))


def get_default_config():
    """Default configuration for the full pipeline."""
    return {
        # Seeds weight initialization, batch shuffling and every sampler in the run. Vary this
        # to produce the repeated runs a mean and standard deviation are computed over; it is
        # separate from dataset.subset_seed, which fixes the benchmark subset itself.
        'seed': 0,

        # Dataset configuration
        'dataset': {
            # 'cifar10', 'cifar100', 'imagenet_lt' or 'inaturalist'. The CIFAR pair is
            # subsampled to imbalance_ratio by dataloaders/cifar_lt_loader.py so the long-tail
            # profile matches the benchmark this work is compared against; the two large
            # datasets arrive long-tailed from their published split files instead.
            'name': 'cifar10',
            'imbalance_ratio': 100,      # n_max / n_min; ignored where the split is fixed
            'num_classes': 10,
            'batch_size': 128,
            'num_workers': 4,
            'data_dir': './data',        # Download target for the CIFAR archives
            # Root of a hand-extracted image tree, for ImageNet-LT and iNaturalist-2018 only.
            # None falls back to IMAGENET_LT_ROOT / INATURALIST_ROOT, which keeps a
            # machine-specific absolute path out of the committed config.
            'data_root': None,
            # None takes the benchmark resolution for the chosen dataset: the native 32 for
            # both CIFAR variants, 224 for the two large ones.
            'image_size': None,
            'subset_seed': 42,           # Fixes which images each class keeps
            # CIFAR only: images per class in the balanced validation set, drawn from the
            # CIFAR training images the long-tailed subset left out. None takes the default
            # (50 for CIFAR-10, 20 for CIFAR-100). Model selection uses this set; the test set
            # is only ever reported.
            'val_per_class': None
        },

        # Model configuration
        'model': {
            # The CIFAR ResNet-32 the long-tailed CIFAR benchmarks report against.
            'architecture': 'ResNet32',
            'feature_dim': 64,   # Overwritten at build time from the actual backbone
            'num_classes': 10
        },

        # Memory Bank configuration
        'memory_bank': {
            'capacity_per_class': 256,
            'alpha_base': 0.1,
            'tail_threshold_percentile': 30.0,
            'tail_refresh_interval': 512  # Samples between tail/head reclassifications
        },

        # Training configuration
        # Optimizer settings follow the standard long-tailed CIFAR protocol (LDAM-DRW ->
        # AREA -> LDAL), so a number produced here is comparable to the published ones.
        'training': {
            'loss_type': 'ldal',          # 'ldal' (paper1 SOTA) or 'csl' (legacy baseline)
            'ldal_tau': 5.0,              # LDAL dynamic importance cap tau (Eq. 4)
            # Fix 1: the LDAL paper (arXiv 2607.25830, Sec. II-D, Table VIII) uses alpha = 1.0 in
            # all experiments; 2.0 scores 78.50 vs 80.19 (CIFAR-10-LT) and 46.48 vs 49.79
            # (CIFAR-100-LT). The author code's default of 2.0 is not what the paper reports.
            'ldal_alpha': 1.0,            # LDAL inter-epoch regularizer strength alpha
            'ldal_epsilon': 1.0,          # LDAL denominator stability epsilon (Eq. 1)
            'ldal_target_scope': 'all',   # 'all' (author setup: all classes) or 'tail' (tail classes only)
            'grad_clip': 1.0,             # Gradient clipping max norm (author setup: 1.0)
            'initial_epochs': 200,
            'synthetic_epochs': 25,       # Enough to integrate synthetic features
            'lr': 0.1,
            'momentum': 0.9,
            'weight_decay': 2e-4,
            'scheduler_type': 'multistep',
            'scheduler_milestones': [160, 180],
            'scheduler_gamma': 0.01,
            'synthetic_lr_scale': 0.02,   # Locked fine-tuning LR (0.02) to strictly protect head class margins
            'logit_adjustment_tau': 0.0,  # Logit adjustment tau at test time (e.g. 0.5-1.0 to level prior; 0.0 to disable)
            # Synthetic features are vectors in the feature space of the frozen backbone.
            # If the backbone keeps training they stop describing anything the classifier
            # sees, so the synthetic stage retrains the classifier only.
            'freeze_backbone_in_synthetic': True,
            # With the backbone frozen, real features are constant, so extracting them once
            # is equivalent to (and far cheaper than) re-running the backbone each epoch.
            'precompute_real_features': True,
            # Reweight the CSL loss using augmented class counts during the synthetic stage,
            # so tail classes are not corrected twice (extra samples *and* a larger loss
            # weight), which costs head accuracy.
            'reweight_csl_for_synthetic': True,
            # Tail accuracy peaks early in the synthetic stage and then declines as the
            # classifier fits the generator's approximation of the tail instead of the real
            # tail. Keep the best-tail epoch and stop once it stops improving, so the stage
            # returns the model it found rather than the last one it happened to produce.
            'restore_best_synthetic': True,
            'synthetic_patience': 8,
            # Fix 5: loss for the synthetic (classifier re-training) stage.
            #   'ce'               plain cross-entropy (the old behaviour). The augmented set is
            #                      still very imbalanced (CIFAR-10 IR100: ~5000 head vs ~350
            #                      tail), so CE drags the classifier back toward the head and
            #                      undoes LDAL's rebalancing.
            #   'balanced_softmax' CE on logits + log(class count in the augmented set)
            #                      (Ren et al., 2020). Default.
            #   'ldal'             a fresh LDALLossFunc for the augmented set.
            'synthetic_loss': 'balanced_softmax',
            # 'random' or 'class_balanced' (WeightedRandomSampler, weight 1/class count, same
            # epoch length). Kept 'random' by default: balanced softmax already corrects for
            # the class prior, and resampling on top of it corrects twice, over-favouring tail.
            'synthetic_sampler': 'random',
            # Fix 6: anchor-set regulariser ("store M1's correct predictions"). M1 = the model
            # entering the synthetic stage. For every real training sample M1 gets right, the
            # retrained classifier is pulled toward M1's output with a distillation KL and a
            # margin hinge, so correct head predictions stay put (y_i - y'_i = 0) and correct
            # tail predictions are not undone.
            #   anchor_scope: 'none' | 'head' | 'head_and_correct_tail' (head, medium and tail)
            'anchor_scope': 'head_and_correct_tail',
            'anchor_lambda': 1.0,          # weight of T^2 * KL(softmax(z_M1/T) || softmax(z/T))
            'anchor_temperature': 2.0,
            'anchor_margin_lambda': 1.0,   # weight of relu(m - (z[y] - max_{k!=y} z[k]))
            'anchor_margin': 0.0,          # m; at 0 the hinge only fires when a prediction flips
            # Acceptance gate: an epoch is kept only if val overall improves, val tail and val
            # head accuracy do not fall below M1's, and at most this fraction of M1-correct head
            # val samples flip (the y_i - y'_i = 0 metric; flip counts are logged per epoch).
            # 0.01 is too strict on CIFAR: CIFAR-10 has only ~114 M1-correct head val samples,
            # so 1% allows ~1 flip. The head-accuracy check is what protects the head overall.
            'max_head_flip_rate': 0.03,
            # Base-model handoff: the model entering round 1 (and the one --baseline-only
            # reports) is the val-best epoch of step 2. False keeps the last epoch.
            'restore_best_base': True,
            # Phase B of each round ("CSL refinement", the professor's order): after the
            # generation fit (phase A) is accepted as M1, fine-tune the classifier from M1 with
            # a fresh LDAL loss targeting tail + medium classes plus the anchor terms on M1's
            # correct predictions, gated against M1 the same way. False skips phase B.
            'csl_refine': True,
            'csl_refine_epochs': 10,
            'csl_refine_lr_scale': 0.01,
            # Fix 7: after the last round, logit-adjustment tau is chosen on VAL from this grid
            # (only when logit_adjustment_tau above is 0; an explicit tau > 0 overrides).
            'logit_adjustment_grid': [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
        },

        # Synthetic generation configuration
        'generation': {
            'num_prompts_per_tail_class': 50,
            'images_per_prompt': 4,
            'generation_rounds': 3,
            'tail_improvement_threshold': 1.0,  # Percentage points; below this, stop early
            'early_stop_on_low_improvement': True,
            'option3_temperature': 0.8,
            'use_blip': True,
            'use_clip': True,
            'num_exemplars_per_tail_class': 5,
            'generate_medium_classes': True,      # Also synthesize for medium classes
            'num_prompts_per_medium_class': 8,    # Focused prompt count for medium classes
            'images_per_medium_prompt': 2,        # Images per prompt for medium classes
            # Stable Diffusion is the expensive half of the synthesis. Disabling it leaves
            # the feature-space DDPM path, which is fast enough to iterate on.
            'use_stable_diffusion': True,
            'sd_inference_steps': 30,
            'sd_image_size': 512,
            'sd_guidance_scale': 7.5,
            # None picks from the card's capacity. True streams the diffusion weights from
            # host memory, which halves VRAM use and costs several times the runtime; set it
            # explicitly only if the automatic choice turns out wrong.
            'sd_low_vram': None,
            # Fix 4: diffusion renders that land far from the real class distribution are
            # discarded. A render is kept if its cosine to the class prototype is at least the
            # q-th quantile of the cosines of that class's REAL training features. (The old
            # absolute threshold 'min_image_feature_confidence' on (cos+1)/2 kept almost
            # everything: features are post-ReLU, so cos >= 0 and (cos+1)/2 >= 0.5 always.)
            'min_image_feature_quantile': 0.05,
            # Floor: if the quantile keeps fewer than this fraction of a class's generated
            # images, keep the top-ranked ones by cosine up to this fraction instead.
            'min_image_keep_fraction': 0.25
        },

        # DDPM configuration
        'ddpm': {
            'enabled': True,
            'num_timesteps': 1000,
            'beta_schedule': 'cosine',
            'hidden_dim': 1024,           # Denoiser width; independent of feature_dim
            'num_layers': 4,
            'training_steps': 10000,      # More training = better feature quality
            'max_epochs': 50,
            'lr': 1e-4,
            'features_per_class': 300,    # Upper bound on synthetic features per tail class
            'sampling_steps': 200,        # Strided reverse diffusion; None uses all steps
            # Generate extra samples and keep only the ones closest to the class prototype,
            # so off-manifold samples are not trained on.
            'oversample_factor': 1.5,
            # Fix 4: class-relative filter, as for generation.min_image_feature_quantile.
            'min_confidence_quantile': 0.05,
            # Floor: keep at least this fraction of the class's synthetic budget (top-ranked
            # by cosine) when the quantile alone keeps fewer. Without it the tightest classes,
            # often the tail, kept as few as 4/300 samples.
            'min_keep_fraction': 0.25,
            'sampling_batch_size': 256,
            # Augmentation aims to bring each tail class up to a typical class count, not
            # past it: this percentile of the real class counts is the target size.
            'balance_target_percentile': 65.0,  # Lift classes towards 65th percentile (~120 samples)
            # ...but never add more than this multiple of a class's real samples. The
            # generator only ever saw those real samples, so the amount of genuinely new
            # information it can supply is bounded by them. Without this cap a 50-sample
            # class ends up ~90% synthetic and the classifier fits the generator's errors.
            'max_synthetic_ratio': 8.0,         # Lifted from 4x to 8x for true minority tail
            'min_synthetic_floor': 60            # Minimum feature floor so 5-sample classes get at least 60 features
        },

        # Paths
        'paths': {
            'checkpoint_dir': './checkpoints',
            'memory_dir': './memory_checkpoints',
            'prompts_dir': './prompts',
            'images_dir': './synthetic_images',
            'features_dir': './synthetic_features',
            'logs_dir': './logs',
            'results_dir': './results'
        }
    }


def merge_config(overrides, base=None):
    """
    Overlay a partial configuration on top of the defaults, section by section.

    A config file therefore only needs to list the keys it wants to change; a file written
    before a new option existed keeps working and picks up that option's default.
    """
    merged = copy.deepcopy(base) if base is not None else get_default_config()
    if not overrides:
        return merged

    for section, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(section), dict):
            merged[section].update(value)
        else:
            merged[section] = value

    return merged


def get_test_config():
    """
    Fast smoke-test configuration.

    Sized to complete on CPU: Stable Diffusion is skipped (minutes per image without a GPU)
    while the feature-space DDPM path, which is the part that drives tail accuracy, stays on.
    """
    return merge_config({
        'dataset': {'imbalance_ratio': 10, 'batch_size': 64, 'num_workers': 2},
        'memory_bank': {'capacity_per_class': 64, 'tail_refresh_interval': 256},
        'training': {
            'initial_epochs': 3,
            'synthetic_epochs': 3,
            'csl_refine_epochs': 3,
            'scheduler_milestones': [2],
        },
        'generation': {
            'num_prompts_per_tail_class': 5,
            'images_per_prompt': 2,
            'generation_rounds': 1,
            'tail_improvement_threshold': 0.5,
            'use_stable_diffusion': False,
            'sd_inference_steps': 20,
        },
        'ddpm': {
            'enabled': True,
            'num_timesteps': 200,
            'hidden_dim': 256,
            'num_layers': 3,
            'training_steps': 600,
            'max_epochs': 15,
            'features_per_class': 200,
            'sampling_steps': 50,
        },
        'paths': {
            'checkpoint_dir': './test_checkpoints',
            'memory_dir': './test_memory',
            'prompts_dir': './test_prompts',
            'images_dir': './test_images',
            'features_dir': './test_features',
            'logs_dir': './test_logs',
            'results_dir': './test_results'
        }
    })
