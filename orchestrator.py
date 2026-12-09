"""
==============================================
MEMORY-CONDITIONED DIFFUSION MODEL ORCHESTRATOR
==============================================
Complete Pipeline Integration for Improving Tail Class Accuracy
Combines all phases: Memory Bank Training, Prompt Generation, 
Image Synthesis, Feature Extraction, and Adaptive Training

Author: Memory-Conditioned Diffusion Framework
Version: 1.0
==============================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset, ConcatDataset
from torchvision import datasets, transforms
import numpy as np
import os
import random
import sys
import json
import argparse
import math
from pathlib import Path

# Windows defaults stdout to cp1252 when it is redirected to a file, which cannot encode the
# status glyphs printed below; without this, piping a run to a log file crashes on first print.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        _stream.reconfigure(encoding='utf-8', errors='replace')
from datetime import datetime
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt

# Import all your existing components
from pipeline_config import get_default_config, merge_config
from dataloaders import (get_lt_loaders, get_default_image_size, get_normalization,
                         get_num_classes, uses_imbalance_ratio)
from models import ResNet32, ResNet34, ResNet50, ResNet56, ResNet101, ResNet110, ResNeXt50

# Fix 8: deeper backbones. CIFAR ResNet-56/110 are the deeper members of the ResNet-32 family
# (64-dim features); ResNet-101 and ResNeXt-50 are ImageNet-style (2048-dim). All take
# image_size and swap in a CIFAR stem for small inputs.
ARCHITECTURES = {
    'ResNet32': ResNet32, 'ResNet56': ResNet56, 'ResNet110': ResNet110,
    'ResNet34': ResNet34, 'ResNet50': ResNet50, 'ResNet101': ResNet101,
    'ResNeXt50': ResNeXt50,
}
ARCHITECTURE_CHOICES = list(ARCHITECTURES)
from utils import CSLLossFunc, LDALLossFunc
from utils.memory_manager import MemoryManager
from utils.visual_exemplar_prompt_generator import VisualExemplarPromptGenerator

# Import Option 3 components
from option3_image_generator import Option3ImageGenerator
from phase3_feature_ddpm import FeatureDDPM
from train_feature_ddpm import FeatureDataset, train_feature_ddpm


class MemoryConditionedOrchestrator:
    """
    Main orchestrator class that manages the entire pipeline:
    1. Creates imbalanced CIFAR-10 dataset
    2. Trains memory bank on imbalanced data
    3. Performs tail class analysis
    4. Generates prompts using Option 3 (BLIP+CLIP)
    5. Generates synthetic images from prompts
    6. Extracts features using DDPM-based method
    7. Trains with hybrid approach (real + synthetic + DDPM features)
    8. Iteratively improves tail class accuracy
    """
    
    def __init__(self, config=None):
        """Initialize the orchestrator with configuration."""
        self.config = self._merge_config(config)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Seed before anything random happens: weight initialization, batch shuffling, DDPM
        # noise and Stable Diffusion latents all draw from the global generators. Reporting a
        # mean and a standard deviation over several runs only means anything if each run is
        # individually reproducible.
        self._seed_everything(self.config['seed'])
        
        # Resolve the input resolution up front so every consumer (backbone stem, generated
        # image preprocessing, exemplar conversion) reads a concrete number rather than the
        # "use the dataset default" placeholder.
        if self.config['dataset'].get('image_size') is None:
            self.config['dataset']['image_size'] = \
                get_default_image_size(self.config['dataset']['name'])
        
        # Initialize tracking metrics.
        # Every evaluation (initial training and synthetic fine-tuning alike) appends one
        # entry to each series, so the final report reflects the whole run rather than only
        # the initial training phase.
        #
        # The unprefixed series are VALIDATION accuracies: every model-selection decision
        # (best checkpoint, early stopping, restore, which classes to target next round) reads
        # them. The `test_` series hold test accuracy of the same models, recorded for
        # reporting only — nothing in the pipeline may branch on them.
        self.metrics = {
            'epoch_losses': [],
            'epoch_accuracies': [],
            'class_accuracies': defaultdict(list),
            'tail_class_accuracies': defaultdict(list),
            'head_class_accuracies': defaultdict(list),
            'tail_group_accuracies': [],
            'medium_group_accuracies': [],
            'head_group_accuracies': [],
            'test_epoch_accuracies': [],
            'test_class_accuracies': defaultdict(list),
            'test_tail_group_accuracies': [],
            'test_medium_group_accuracies': [],
            'test_head_group_accuracies': [],
            'stage_boundaries': [],
            'generation_rounds': [],
            'round_summaries': [],
            'synthetic_samples_generated': defaultdict(int)
        }
        
        # Snapshot of performance after initial training, before any synthetic data
        self.baseline_snapshot = None
        
        # Generated images are written under this, so two runs — and two datasets, whose tail
        # class indices can coincide — never write to the same filenames.
        self.run_id = (f"{self.config['dataset']['name']}_"
                       f"{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        
        # Replaced with the dataset's real label names in step 1; placeholders until then so
        # that anything logging a class can do so before the data is loaded.
        self.class_names = [f"class_{i}" for i in range(self.config['model']['num_classes'])]
        self.tail_classes = []
        self.medium_classes = []
        self.head_classes = []
        self.samples_per_class = []
        
        # Setup directories
        self._setup_directories()
        
        print("\n" + "="*80)
        print("MEMORY-CONDITIONED DIFFUSION MODEL ORCHESTRATOR INITIALIZED")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Configuration loaded:")
        for key, value in self.config.items():
            if isinstance(value, dict):
                print(f"  {key}:")
                for k, v in value.items():
                    print(f"    {k}: {v}")
            else:
                print(f"  {key}: {value}")
        print("="*80 + "\n")
    
    @staticmethod
    def _seed_everything(seed):
        """
        Seed every generator the run draws from.

        `dataset.subset_seed` is deliberately *not* tied to this. Which images make up the
        long-tailed subset is a property of the benchmark, so it stays fixed across seeds and
        only the training randomness varies — otherwise a spread across seeds would mix
        run-to-run variance with dataset-to-dataset variance and mean neither.
        """
        seed = int(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _merge_config(self, config):
        """Overlay a user configuration on top of the shared defaults."""
        return merge_config(config)
    
    @staticmethod
    def _get_default_config():
        """Get default configuration for the pipeline (see pipeline_config.py)."""
        return get_default_config()
    
    def _setup_directories(self):
        """Create necessary directories."""
        for path_key, path_value in self.config['paths'].items():
            Path(path_value).mkdir(parents=True, exist_ok=True)
        print("✓ Directories created")
    
    def step1_create_imbalanced_dataset(self):
        """Step 1: Build the long-tailed training set for the configured benchmark."""
        dataset_config = self.config['dataset']
        dataset_name = dataset_config['name']
        
        print("\n" + "="*80)
        print(f"STEP 1: CREATING IMBALANCED {dataset_name.upper()} DATASET")
        print("="*80)
        
        # Routed through dataloaders/registry.py so this pipeline and the baselines it is
        # compared against are trained on the same images with the same preprocessing. CIFAR
        # is subsampled to a chosen imbalance ratio; ImageNet-LT and iNaturalist-2018 instead
        # come long-tailed already, from their published split files.
        loader_args = {
            'dataset': dataset_name,
            'batch_size': dataset_config['batch_size'],
            'num_workers': dataset_config['num_workers'],
            'image_size': dataset_config['image_size'],
        }
        loader_args['seed'] = dataset_config['subset_seed']
        if uses_imbalance_ratio(dataset_name):
            loader_args['imbalance_ratio'] = dataset_config['imbalance_ratio']
            loader_args['data_dir'] = dataset_config['data_dir']
            loader_args['val_per_class'] = dataset_config.get('val_per_class')
        else:
            loader_args['imbalance_ratio'] = None
            loader_args['data_root'] = dataset_config.get('data_root')
        
        bundle = get_lt_loaders(**loader_args)
        
        self.train_loader = bundle['train_loader']
        self.train_eval_loader = bundle['train_eval_loader']
        # val drives every model-selection decision; test is evaluated for reporting only.
        self.val_loader = bundle['val_loader']
        self.test_loader = bundle['test_loader']
        self.class_names = bundle['class_names']
        
        # Record the resolution that was actually used, since it may have been left to the
        # dataset's default. The backbone stem and generated-image preprocessing both key off
        # this, and they have to agree with the loader.
        dataset_config['image_size'] = bundle['image_size']
        
        samples_per_class = bundle['samples_per_class']
        self.samples_per_class = samples_per_class
        
        num_classes = bundle['num_classes']
        if num_classes != self.config['model']['num_classes']:
            raise ValueError(
                f"{dataset_name} has {num_classes} classes but the model is configured for "
                f"{self.config['model']['num_classes']}"
            )
        
        tail_percentile = self.config['memory_bank']['tail_threshold_percentile']
        tail_threshold = np.percentile(samples_per_class, tail_percentile)
        head_threshold = np.percentile(samples_per_class, 100 - tail_percentile)
        self.tail_classes = [i for i, count in enumerate(samples_per_class)
                             if count <= tail_threshold]
        self.head_classes = [i for i, count in enumerate(samples_per_class)
                             if count >= head_threshold]
        self.medium_classes = [i for i, count in enumerate(samples_per_class)
                               if tail_threshold < count < head_threshold]
        
        print(f"\n✓ Dataset created successfully")
        print(f"  Total samples: {sum(samples_per_class)}")
        print(f"  Input resolution: {bundle['image_size']}x{bundle['image_size']}")
        print(f"  Validation (selection): {len(self.val_loader.dataset)} images  |  "
              f"Test (reporting only): {len(self.test_loader.dataset)} images")
        print(f"  Imbalance ratio: {max(samples_per_class) / max(1, min(samples_per_class)):.1f}"
              f" ({max(samples_per_class)} to {min(samples_per_class)} per class)")
        
        # Listing every class is unreadable on CIFAR-100, so only do it for small label sets.
        if num_classes <= 20:
            print("  Samples per class:")
            for cls_idx, count in enumerate(samples_per_class):
                group = ("TAIL" if cls_idx in self.tail_classes
                         else "HEAD" if cls_idx in self.head_classes else "MED")
                print(f"    {self.class_names[cls_idx]:10s} [{group}]: {count}")
        else:
            print(f"  Head classes: {len(self.head_classes)}, "
                  f"tail classes: {len(self.tail_classes)}, "
                  f"medium: {num_classes - len(self.head_classes) - len(self.tail_classes)}")
        
        return self.train_loader.dataset, samples_per_class

    def _build_criterion(self, samples_per_class=None):
        """
        Build the classification loss function based on config.
        Supports:
            - 'ldal': Learning-Dynamics Aware Loss (arXiv:2607.25830)
            - 'csl': Legacy Cost-Sensitive Loss
        """
        loss_type = self.config['training'].get('loss_type', 'ldal').lower()
        num_classes = self.config['model']['num_classes']
        
        tail_classes = getattr(self, 'tail_classes', [])
        if loss_type == 'ldal':
            tau = self.config['training'].get('ldal_tau', 5.0)
            alpha = self.config['training'].get('ldal_alpha', 2.0)
            epsilon = self.config['training'].get('ldal_epsilon', 1.0)
            target_scope = self.config['training'].get('ldal_target_scope', 'all')
            target_classes = list(range(num_classes)) if target_scope == 'all' else tail_classes
            print(f"Using LDALLossFunc (tau={tau}, alpha={alpha}, epsilon={epsilon}, target_scope={target_scope} [{len(target_classes)} classes])")
            return LDALLossFunc(
                target_minority_classes=target_classes,
                num_classes=num_classes,
                tau=tau,
                alpha=alpha,
                epsilon=epsilon
            ).to(self.device)
        else:
            print("Using legacy CSLLossFunc")
            return CSLLossFunc(
                target_class_index=tail_classes,
                num_classes=num_classes,
                samples_per_class=samples_per_class
            ).to(self.device)
    
    def step2_train_memory_bank(self, epochs=20):
        """Step 2: Train model with memory bank on imbalanced dataset."""
        print("\n" + "="*80)
        print("STEP 2: TRAINING MEMORY BANK ON IMBALANCED DATA")
        print("="*80)
        
        # The ImageNet backbones need their stem swapped for small inputs: at 32x32 the
        # 7x7-stride-2 conv plus maxpool would shrink the image to 8x8 before the residual
        # blocks. They take image_size and adapt themselves. ResNet32 is natively a CIFAR
        # network and has no such stem.
        image_size = self.config['dataset']['image_size']
        num_classes = self.config['model']['num_classes']
        
        architectures = ARCHITECTURES
        name = self.config['model']['architecture']
        if name not in architectures:
            raise ValueError(
                f"Unknown architecture {name!r}; expected one of {sorted(architectures)}")
        
        self.model = architectures[name](
            num_classes=num_classes, image_size=image_size).to(self.device)
        
        param_count = sum(p.numel() for p in self.model.parameters())
        print(f"  Backbone: {name} ({param_count:,} parameters, {image_size}x{image_size} input)")
        
        # Take the feature width from the backbone rather than the config: ResNet50 produces
        # 2048 and ResNet34 512 where the CIFAR ResNet-32 produces 64, and the DDPM and saved
        # report must agree with whichever is actually in use.
        self.config['model']['feature_dim'] = self._get_feature_dim()
        
        # Initialize memory manager with memory bank
        self.memory_manager = MemoryManager(
            model=self.model,
            num_classes=self.config['model']['num_classes'],
            capacity_per_class=self.config['memory_bank']['capacity_per_class'],
            alpha_base=self.config['memory_bank']['alpha_base'],
            tail_threshold_percentile=self.config['memory_bank']['tail_threshold_percentile'],
            device=self.device,
            save_dir=self.config['paths']['memory_dir'],
            tail_refresh_interval=self.config['memory_bank']['tail_refresh_interval']
        )
        
        # Load CLIP/BLIP now rather than in round 1 (see _preflight_generation_models).
        if getattr(self, '_preflight_generation', False):
            print("Preflight: loading CLIP/BLIP before training starts...")
            rng_state = self._capture_rng_state()
            generator = self._ensure_prompt_generator()
            self._restore_rng_state(rng_state)
            if (self.config['generation']['use_blip'] and not generator.captioning_available) or \
               (self.config['generation']['use_clip'] and not generator.ranking_available):
                print("  WARNING: BLIP and/or CLIP could not be loaded; prompts will fall back to "
                      "class-name templates. Install CLIP/transformers and check network access "
                      "if that is not intended.")

        # Initialize loss criterion (LDAL or CSL depending on config)
        self.criterion = self._build_criterion(self.samples_per_class)
        
        # Initialize optimizer
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config['training']['lr'],
            momentum=self.config['training']['momentum'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # Learning rate scheduler
        sched_type = self.config['training'].get('scheduler_type', 'multistep')
        if sched_type == 'cosine':
            t_max = int(self.config['training'].get('scheduler_t_max', self.config['training']['initial_epochs']))
            eta_min = float(self.config['training'].get('scheduler_eta_min', 0.0))
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=t_max, eta_min=eta_min
            )
            print(f"  Scheduler: CosineAnnealingLR (T_max={t_max}, eta_min={eta_min})")
        elif sched_type == 'lambda_exp':
            gamma = float(self.config['training'].get('scheduler_gamma', 0.99))
            self.scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda ep: gamma ** ep
            )
            print(f"  Scheduler: LambdaLR exponential decay ({gamma} ** epoch)")
        else:
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=self.config['training']['scheduler_milestones'],
                gamma=self.config['training']['scheduler_gamma']
            )
            print(f"  Scheduler: MultiStepLR (milestones={self.config['training']['scheduler_milestones']}, gamma={self.config['training']['scheduler_gamma']})")
        
        # Training loop
        best_acc = 0.0
        best_epoch = -1
        best_state = None
        self.metrics['stage_boundaries'].append({
            'index': len(self.metrics['epoch_accuracies']),
            'label': 'initial training'
        })
        
        for epoch in range(epochs):
            print(f"\nEpoch [{epoch+1}/{epochs}]")
            
            # Train
            train_loss, train_acc = self._train_epoch(epoch)
            
            # Validate (selection only). Fix 2: test is not evaluated per epoch, only once on
            # the model this stage returns, below.
            val_loss, val_acc, class_accuracies = self._evaluate(epoch, verbose=True, split='val')

            # Track metrics
            self._record_evaluation(train_loss, val_acc, class_accuracies)
            
            # Save checkpoint (chosen on validation accuracy) and keep it in memory, so the
            # model handed to the synthetic rounds (and reported by --baseline-only) is the
            # val-best epoch rather than whatever the last epoch produced.
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in self.model.state_dict().items()}
                self._save_checkpoint(epoch, val_acc)
            
            # Save memory bank
            if (epoch + 1) % 5 == 0:
                self._save_memory_bank(epoch)
            
            self.scheduler.step()
        
        print(f"\n✓ Memory bank training completed")
        print(f"  Best validation accuracy: {best_acc:.2f}%")

        # Base-model handoff: restore the val-best epoch. Both the full pipeline and
        # --baseline-only go through here, so both report and build on the same model.
        # (training.restore_best_base: False keeps the last epoch, the old behaviour.)
        if self.config['training'].get('restore_best_base', True) and best_state is not None:
            self.model.load_state_dict(best_state)
            _, restored_acc, restored_class_acc = self._evaluate(split='val')
            self._replace_last_evaluation(restored_acc, restored_class_acc)
            print(f"  Restored val-best base model from epoch {best_epoch + 1} "
                  f"(val {restored_acc:.2f}%)")
        self.base_selected_epoch = best_epoch if self.config['training'].get(
            'restore_best_base', True) else epochs - 1

        # Fix 2: test once, on the model this stage returns (the val-best epoch), for the report.
        self._record_stage_test('base training')

        # Freeze the pre-synthesis result so later rounds are measured against it. The top
        # level is validation (what decisions compare against); 'test' is the same model on the
        # test set, kept for the report.
        self.baseline_snapshot = self._snapshot_from_metrics(prefix='')
        self.baseline_snapshot['test'] = self._snapshot_from_metrics(prefix='test_')
        
        # Perform tail class analysis
        tail_analysis = self.memory_manager.memory_bank.get_tail_classes()
        tail_analysis = [int(x) for x in tail_analysis]
        self._save_tail_analysis(tail_analysis)
        
        return best_acc
    
    def _train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs, features = self.model(inputs, return_features=True)
            loss = self.criterion(labels, outputs, epoch)
            
            loss.backward()
            grad_clip = self.config['training'].get('grad_clip', 1.0)
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
            self.optimizer.step()
            
            # Update memory bank from the features this pass already produced
            self.memory_manager.update_memory_from_features(labels, features)
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': train_loss/total,
                'acc': 100.*correct/total
            })
        
        return train_loss/total, 100.*correct/total
    
    def _eval_loader(self, split):
        """The loader for a split. Never falls back from val to test."""
        if split == 'val':
            loader = getattr(self, 'val_loader', None)
            if loader is None:
                # Never fall back to the test set: that would silently reintroduce leakage.
                raise RuntimeError("No validation loader; step 1 must set self.val_loader")
            return loader
        if split == 'test':
            return self.test_loader
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    
    def _log_prior_tensor(self):
        """log of the REAL training class prior, for logit adjustment."""
        if getattr(self, '_log_prior', None) is None or self._log_prior.device != self.device:
            counts = torch.tensor(self.samples_per_class, dtype=torch.float32, device=self.device)
            self._log_prior = torch.log(counts / counts.sum() + 1e-12)
        return self._log_prior
    
    def _evaluate(self, epoch=0, verbose=False, split='val', tau=None, return_preds=False):
        """
        Evaluate on the validation split (default) or the test split in a single pass.
        
        Returns overall accuracy and per-class accuracies together, since the tail metric is
        derived from the same predictions and does not warrant a second pass over the data.
        
        `split='val'` is for every model-selection decision. `split='test'` is for reporting
        only: no checkpoint choice, early stop or class targeting may depend on its result,
        otherwise the reported number is tuned on the test set.
        """
        loader = self._eval_loader(split)
        # `tau` overrides the configured logit-adjustment strength (used by the val-tuned
        # logit-adjustment search); None means the configured value.
        if tau is None:
            tau = float(self.config['training'].get('logit_adjustment_tau', 0.0))
        all_preds = []
        
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        num_classes = self.config['model']['num_classes']
        class_correct = torch.zeros(num_classes)
        class_total = torch.zeros(num_classes)
        
        with torch.no_grad():
            for inputs, labels in tqdm(loader, desc=f"Eval [{split}]", leave=False):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                # Plain cross-entropy: the CSL criterion carries per-epoch prediction
                # counters used to steer tail weighting, and feeding test predictions into
                # them would corrupt a training signal with validation data.
                # Optional Logit Adjustment: post-hoc prior compensation
                if tau > 0:
                    outputs = outputs - tau * self._log_prior_tensor()

                loss = F.cross_entropy(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                labels_cpu = labels.cpu()
                hits = predicted.eq(labels).cpu().float()
                class_total += torch.bincount(labels_cpu, minlength=num_classes).float()
                class_correct += torch.bincount(labels_cpu, weights=hits, minlength=num_classes)
                if return_preds:
                    all_preds.append(torch.stack([predicted.cpu(), labels_cpu]))
        
        val_acc = 100. * correct / total
        class_accuracies = {
            cls: (100. * class_correct[cls] / class_total[cls]).item()
            for cls in range(num_classes) if class_total[cls] > 0
        }
        
        if verbose:
            print(f"\n  [{split}] Overall Accuracy: {val_acc:.2f}%")
            print(f"  Tail group: {self._group_accuracy(class_accuracies, self.tail_classes):.2f}%"
                  f"  |  Head group: {self._group_accuracy(class_accuracies, self.head_classes):.2f}%")
            print("  Class-wise Accuracy:")
            for cls_idx in range(num_classes):
                acc = class_accuracies.get(cls_idx, 0.0)
                class_type = "TAIL" if cls_idx in self.tail_classes else "HEAD" if cls_idx in self.head_classes else "MED"
                print(f"    {self.class_names[cls_idx]:10s} [{class_type}]: {acc:.2f}%")
        
        if return_preds:
            # [2, N]: row 0 predictions, row 1 labels, in (unshuffled) loader order
            return val_loss/total, val_acc, class_accuracies, torch.cat(all_preds, dim=1)
        return val_loss/total, val_acc, class_accuracies
    
    def _evaluate_tau_grid(self, split, taus):
        """
        Accuracy for every logit-adjustment tau in one pass over a split (Fix 7).

        Returns {tau: (overall_acc, class_accuracies)}. Computed batch by batch so the full
        logit matrix (24k x 8142 on iNaturalist) never has to be held in memory.
        """
        loader = self._eval_loader(split)
        num_classes = self.config['model']['num_classes']
        log_prior = self._log_prior_tensor()
        class_total = torch.zeros(num_classes)
        class_correct = {t: torch.zeros(num_classes) for t in taus}
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in tqdm(loader, desc=f"LA grid [{split}]", leave=False):
                outputs = self.model(inputs.to(self.device))
                labels_cpu = labels.cpu()
                class_total += torch.bincount(labels_cpu, minlength=num_classes).float()
                for t in taus:
                    hits = (outputs - t * log_prior).argmax(1).cpu().eq(labels_cpu).float()
                    class_correct[t] += torch.bincount(labels_cpu, weights=hits, minlength=num_classes)
        total = class_total.sum().item()
        results = {}
        for t in taus:
            class_acc = {c: (100. * class_correct[t][c] / class_total[c]).item()
                         for c in range(num_classes) if class_total[c] > 0}
            results[t] = (100. * class_correct[t].sum().item() / total, class_acc)
        return results
    
    @staticmethod
    def _group_accuracy(class_accuracies, class_ids):
        """Mean per-class accuracy over a group of classes."""
        values = [class_accuracies.get(cls, 0.0) for cls in class_ids]
        return float(np.mean(values)) if values else 0.0
    
    def _snapshot_from_metrics(self, prefix=''):
        """Latest overall/group/per-class accuracy from the val ('') or test ('test_') series."""
        m = self.metrics
        last = lambda key: m[prefix + key][-1] if m.get(prefix + key) else 0.0
        return {
            'overall': last('epoch_accuracies'),
            'tail': last('tail_group_accuracies'),
            'medium': last('medium_group_accuracies'),
            'head': last('head_group_accuracies'),
            'per_class': {cls: accs[-1] for cls, accs in m[prefix + 'class_accuracies'].items()
                          if accs},
        }
    
    def _evaluate_groups(self, split):
        """Evaluate one split and return (overall, class_accs, tail, medium, head)."""
        _, acc, class_acc = self._evaluate(split=split)
        return (acc, class_acc,
                self._group_accuracy(class_acc, self.tail_classes),
                self._group_accuracy(class_acc, self.medium_classes),
                self._group_accuracy(class_acc, self.head_classes))
    
    def _record_test(self, test_acc, test_class_accuracies, replace=False):
        """Append (or overwrite the last) test-set point. Reporting only."""
        m = self.metrics
        values = {
            'test_epoch_accuracies': test_acc,
            'test_tail_group_accuracies': self._group_accuracy(test_class_accuracies, self.tail_classes),
            'test_medium_group_accuracies': self._group_accuracy(test_class_accuracies, self.medium_classes),
            'test_head_group_accuracies': self._group_accuracy(test_class_accuracies, self.head_classes),
        }
        for key, value in values.items():
            if replace and m[key]:
                m[key][-1] = value
            else:
                m[key].append(value)
        for cls_idx in range(self.config['model']['num_classes']):
            value = test_class_accuracies.get(cls_idx, 0.0)
            series = m['test_class_accuracies'][cls_idx]
            if replace and series:
                series[-1] = value
            else:
                series.append(value)
    
    def _record_stage_test(self, label):
        """
        Evaluate test once at the end of a stage (Fix 2) and record it for the report.

        The point is tied to the index of the current last validation point so plots can
        place it; nothing in the pipeline reads it back for a decision.
        """
        _, test_acc, test_class_acc = self._evaluate(split='test')
        self._record_test(test_acc, test_class_acc)
        self.metrics.setdefault('test_points', []).append({
            'index': len(self.metrics['epoch_accuracies']) - 1,
            'label': label,
            'overall': test_acc,
        })
        print(f"  Test at end of {label} (report only): {test_acc:.2f}%")
        return test_acc, test_class_acc

    def _record_evaluation(self, train_loss, val_acc, class_accuracies,
                           test_acc=None, test_class_accuracies=None):
        """Append one evaluation point to every metric series (val, and test if given)."""
        if test_acc is not None:
            self._record_test(test_acc, test_class_accuracies or {})
        self.metrics['epoch_losses'].append(train_loss)
        self.metrics['epoch_accuracies'].append(val_acc)
        
        for cls_idx in range(self.config['model']['num_classes']):
            self.metrics['class_accuracies'][cls_idx].append(class_accuracies.get(cls_idx, 0.0))
        
        for cls_idx in self.tail_classes:
            self.metrics['tail_class_accuracies'][cls_idx].append(class_accuracies.get(cls_idx, 0.0))
        
        for cls_idx in self.head_classes:
            self.metrics['head_class_accuracies'][cls_idx].append(class_accuracies.get(cls_idx, 0.0))
        
        self.metrics['tail_group_accuracies'].append(
            self._group_accuracy(class_accuracies, self.tail_classes))
        self.metrics['medium_group_accuracies'].append(
            self._group_accuracy(class_accuracies, self.medium_classes))
        self.metrics['head_group_accuracies'].append(
            self._group_accuracy(class_accuracies, self.head_classes))
    
    def _replace_last_evaluation(self, val_acc, class_accuracies,
                                 test_acc=None, test_class_accuracies=None):
        """
        Overwrite the most recent evaluation point, keeping the recorded training loss.
        
        Used when a stage restores an earlier checkpoint: the series then ends on the model
        the stage returns instead of on the epoch that happened to run last.
        """
        if not self.metrics['epoch_accuracies']:
            return
        
        if test_acc is not None:
            self._record_test(test_acc, test_class_accuracies or {}, replace=True)
        self.metrics['epoch_accuracies'][-1] = val_acc
        
        for cls_idx in range(self.config['model']['num_classes']):
            self.metrics['class_accuracies'][cls_idx][-1] = class_accuracies.get(cls_idx, 0.0)
        
        for cls_idx in self.tail_classes:
            self.metrics['tail_class_accuracies'][cls_idx][-1] = class_accuracies.get(cls_idx, 0.0)
        
        for cls_idx in self.head_classes:
            self.metrics['head_class_accuracies'][cls_idx][-1] = class_accuracies.get(cls_idx, 0.0)
        
        self.metrics['tail_group_accuracies'][-1] = \
            self._group_accuracy(class_accuracies, self.tail_classes)
        if self.metrics['medium_group_accuracies']:
            self.metrics['medium_group_accuracies'][-1] = \
                self._group_accuracy(class_accuracies, self.medium_classes)
        self.metrics['head_group_accuracies'][-1] = \
            self._group_accuracy(class_accuracies, self.head_classes)
    
    def _ensure_prompt_generator(self):
        """
        Load the Option 3 prompt generator (CLIP + BLIP) once and reuse it across rounds; each
        model is several hundred megabytes and reloading per round is pure overhead.
        """
        if getattr(self, 'prompt_generator', None) is not None:
            return self.prompt_generator
        # Exemplars arrive normalized with the dataset's statistics; the generator needs
        # them to undo that before BLIP and CLIP see the images.
        pixel_mean, pixel_std = get_normalization(self.config['dataset']['name'])
        self.prompt_generator = VisualExemplarPromptGenerator(
            memory_manager=self.memory_manager,
            device=str(self.device),
            pixel_mean=pixel_mean,
            pixel_std=pixel_std,
            use_blip=self.config['generation']['use_blip'],
            use_clip=self.config['generation']['use_clip'],
            cache_dir=os.path.join(self.config['paths']['logs_dir'], 'clip_cache')
        )
        return self.prompt_generator

    def _ensure_image_generator(self):
        """Load Stable Diffusion once and reuse it across rounds."""
        if getattr(self, 'image_generator', None) is None:
            self.image_generator = Option3ImageGenerator(
                model_type="stable_diffusion",
                device=str(self.device),
                output_dir=self.config['paths']['images_dir'],
                low_vram=self.config['generation'].get('sd_low_vram')
            )
        return self.image_generator

    @staticmethod
    def _capture_rng_state():
        """Snapshot every global generator the run draws from."""
        return {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    @staticmethod
    def _restore_rng_state(state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        if state['cuda'] is not None:
            torch.cuda.set_rng_state_all(state['cuda'])

    def _preflight_generation_models(self):
        """
        Load Stable Diffusion before the (hours-long) base training starts.

        Without this, a missing download, no network access or an out-of-memory card is only
        discovered in round 1, after the whole base training has run, and there is no resume.
        CLIP and BLIP are loaded right after the memory manager exists (see step 2); they fall
        back to class-name prompts instead of failing, which is reported there.
        """
        self._preflight_generation = True
        if self.config['generation']['use_stable_diffusion']:
            print("\nPreflight: loading Stable Diffusion before training starts...")
            # Loading models can consume the global RNG; restoring it keeps the base model of
            # a full run identical to the one a --baseline-only run with the same seed trains.
            rng_state = self._capture_rng_state()
            self._ensure_image_generator()
            self._restore_rng_state(rng_state)

    def step3_generate_prompts(self, target_classes=None):
        """Step 3: Generate prompts using Option 3 (BLIP+CLIP)."""
        print("\n" + "="*80)
        print("STEP 3: GENERATING PROMPTS USING OPTION 3 (BLIP+CLIP)")
        print("="*80)
        
        if target_classes is None:
            target_classes = list(self.tail_classes)
            if self.config['generation'].get('generate_medium_classes', False):
                target_classes = sorted(list(set(self.tail_classes + getattr(self, 'medium_classes', []))))
            
        self._ensure_prompt_generator()

        num_exemplars = self.config['generation']['num_exemplars_per_tail_class']
        exemplars = self._select_tail_exemplar_images(target_classes=target_classes, num_exemplars=num_exemplars)
        
        all_prompts = {}
        all_captions = {}
        
        for cls_idx in target_classes:
            is_medium = hasattr(self, 'medium_classes') and cls_idx in self.medium_classes
            group_tag = "MEDIUM" if is_medium else "TAIL"
            print(f"\nGenerating prompts for class {cls_idx} ({self.class_names[cls_idx]} [{group_tag}])...")
            
            num_prompts = (
                self.config['generation'].get('num_prompts_per_medium_class', 8)
                if is_medium else
                self.config['generation']['num_prompts_per_tail_class']
            )
            class_exemplars = exemplars.get(cls_idx, [])
            prompts, captions = self.prompt_generator.generate_prompts_from_exemplars(
                class_idx=cls_idx,
                class_name=self.class_names[cls_idx],
                exemplar_images=class_exemplars,
                num_prompts=num_prompts,
                temperature=self.config['generation']['option3_temperature']
            )
            
            all_prompts[cls_idx] = prompts
            all_captions[cls_idx] = captions
            
            print(f"  Exemplars selected: {len(class_exemplars)}")
            if captions:
                print(f"  Exemplar captions: {captions[:2]}")
            print(f"  Generated {len(prompts)} prompts")
            print("  Sample prompts:")
            for i, prompt in enumerate(prompts[:3]):
                print(f"    {i+1}. {prompt}")
        
        # Save prompts
        prompts_file = os.path.join(
            self.config['paths']['prompts_dir'],
            f"option3_prompts_round{len(self.metrics['generation_rounds'])}.json"
        )
        
        with open(prompts_file, 'w') as f:
            json.dump({
                'metadata': {
                    'blip_available': self.prompt_generator.captioning_available,
                    'clip_available': self.prompt_generator.ranking_available,
                    'num_exemplars_per_class': num_exemplars
                },
                'captions': {str(k): v for k, v in all_captions.items()},
                'prompts': {str(k): v for k, v in all_prompts.items()}
            }, f, indent=2)
        
        print(f"\n✓ Prompts saved to {prompts_file}")
        self.current_prompts = all_prompts
        
        return all_prompts
    
    def _select_tail_exemplar_images(self, target_classes=None, num_exemplars=5):
        """
        Pick the real training images that best represent each target class.
        
        The memory bank's EMA prototype defines what the model currently believes the class
        looks like; the images whose features sit closest to it are the class's visual
        exemplars. Prototype and features live in the same backbone feature space, so this
        is a direct comparison and needs no cross-space projection.
        
        Returns:
            Dict[class_id -> list of normalized image tensors]
        """
        if target_classes is None:
            target_classes = list(self.tail_classes)
            if self.config['generation'].get('generate_medium_classes', False):
                target_classes = sorted(list(set(self.tail_classes + getattr(self, 'medium_classes', []))))
            
        print(f"\nSelecting {num_exemplars} visual exemplars per target class from memory prototypes...")
        
        target_set = set(target_classes)
        prototypes = {
            cls: F.normalize(self.memory_manager.memory_bank.get_prototype(cls).flatten(), dim=0)
            for cls in target_set
        }
        
        # Keep only the running best-k per class rather than every candidate
        best = {cls: [] for cls in target_set}
        
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in tqdm(self.train_eval_loader, desc="Scoring exemplars", leave=False):
                inputs_device = inputs.to(self.device)
                _, features = self.model(inputs_device, return_features=True)
                features = F.normalize(features, dim=1)
                
                for cls in target_set:
                    mask = labels == cls
                    if not bool(mask.any()):
                        continue
                    
                    similarities = features[mask.to(features.device)] @ prototypes[cls]
                    class_images = inputs[mask]
                    
                    for score, image in zip(similarities.cpu().tolist(), class_images):
                        best[cls].append((score, image))
                    
                    best[cls].sort(key=lambda item: item[0], reverse=True)
                    del best[cls][num_exemplars:]
        
        return {cls: [image for _, image in entries] for cls, entries in best.items()}
    
    def step4_generate_images(self, prompts):
        """Step 4: Generate synthetic images from prompts."""
        print("\n" + "="*80)
        print("STEP 4: GENERATING SYNTHETIC IMAGES")
        print("="*80)
        
        if not self.config['generation']['use_stable_diffusion']:
            print("Stable Diffusion generation disabled; relying on feature-space synthesis only.")
            self.current_images = {}
            return {}
        
        self._ensure_image_generator()

        round_idx = len(self.metrics['generation_rounds'])
        images_per_prompt = self.config['generation']['images_per_prompt']
        generated_images = {}
        
        for cls_idx, class_prompts in prompts.items():
            cls_idx = int(cls_idx) if isinstance(cls_idx, str) else cls_idx
            is_medium = hasattr(self, 'medium_classes') and cls_idx in self.medium_classes
            images_for_class = (
                self.config['generation'].get('images_per_medium_prompt', 2)
                if is_medium else images_per_prompt
            )
            print(f"\nGenerating images for class {cls_idx} ({self.class_names[cls_idx]} [{'MEDIUM' if is_medium else 'TAIL'}])...")
            
            class_images = []
            for prompt in tqdm(class_prompts, desc="Generating"):
                images = self.image_generator.generate_batch(
                    prompts=[prompt],
                    class_idx=cls_idx,
                    num_images_per_prompt=images_for_class,
                    num_inference_steps=self.config['generation']['sd_inference_steps'],
                    image_size=self.config['generation']['sd_image_size'],
                    guidance_scale=self.config['generation']['sd_guidance_scale'],
                    subdir=f"{self.run_id}/round{round_idx}"
                )
                class_images.extend(images)
                
                # Track synthetic samples
                self.metrics['synthetic_samples_generated'][cls_idx] += len(images)
            
            generated_images[cls_idx] = class_images
            print(f"  Generated {len(class_images)} images")
        
        print(f"\n✓ Image generation completed")
        self.current_images = generated_images
        
        return generated_images
    
    def step5_extract_features(self, images=None, target_classes=None):
        """Step 5: Extract features from synthetic images and train DDPM."""
        print("\n" + "="*80)
        print("STEP 5: EXTRACTING FEATURES (INCLUDING DDPM)")
        print("="*80)
        
        if target_classes is None:
            target_classes = list(self.tail_classes)
            if self.config['generation'].get('generate_medium_classes', False):
                target_classes = sorted(list(set(self.tail_classes + getattr(self, 'medium_classes', []))))
            
        synthetic_features = {}
        
        # The synthetic features must describe the same feature space the classifier will be
        # trained in, so extraction runs with the backbone in eval mode.
        self.model.eval()
        
        # Real features are needed for DDPM training and for confidence filtering, and are
        # reused by step 6, so extract them once here.
        self.real_features = self._extract_real_features()
        
        # Extract features from generated images
        if images:
            print("\nExtracting features from synthetic images...")
            quantile = float(self.config['generation'].get('min_image_feature_quantile', 0.05))
            min_keep_fraction = float(self.config['generation'].get('min_image_keep_fraction', 0.25))
            
            for cls_idx, class_images in images.items():
                cls_idx = int(cls_idx) if isinstance(cls_idx, str) else cls_idx
                class_features = self._extract_features_from_image_paths(class_images)
                
                if class_features.numel() == 0:
                    print(f"  Class {cls_idx}: no features extracted")
                    continue
                
                # Diffusion images are photorealistic 512px renders, not CIFAR photos, so
                # some land far from the real class distribution. Training on those hurts the
                # class they are supposed to help, so they are filtered the same way DDPM
                # samples are.
                kept, mean_cos, threshold = self._filter_by_prototype_confidence(
                    class_features, self.real_features.get(cls_idx), quantile,
                    min_keep_fraction=min_keep_fraction, label=f"Class {cls_idx} images")
                
                if kept.shape[0] == 0:
                    print(f"  Class {cls_idx}: all {class_features.shape[0]} image features "
                          f"below the real-feature q{quantile:.2f} cosine {threshold:.3f}, skipping")
                    continue
                
                synthetic_features[cls_idx] = kept
                print(f"  Class {cls_idx}: kept {kept.shape[0]}/{class_features.shape[0]} "
                      f"image features (cos >= {threshold:.3f}; mean cos {mean_cos:.3f})")
        
        # Train DDPM for additional feature generation
        if self.config['ddpm']['enabled']:
            print("\nTraining DDPM for feature generation...")
            ddpm_features = self._train_and_generate_ddpm_features(self.real_features, target_classes=target_classes)
            
            # Combine features
            for cls_idx, features in ddpm_features.items():
                if cls_idx in synthetic_features:
                    synthetic_features[cls_idx] = torch.cat([
                        synthetic_features[cls_idx].cpu(), features.cpu()
                    ])
                else:
                    synthetic_features[cls_idx] = features.cpu()
        
        # Save features
        features_file = os.path.join(
            self.config['paths']['features_dir'],
            f"synthetic_features_round{len(self.metrics['generation_rounds'])}.pt"
        )
        torch.save(synthetic_features, features_file)
        
        print(f"\n✓ Features saved to {features_file}")
        self.current_synthetic_features = synthetic_features
        
        return synthetic_features
    
    def _extract_real_features(self):
        """Extract features for every real training image, grouped by class."""
        print("\nExtracting real features (deterministic transform)...")
        num_classes = self.config['model']['num_classes']
        buckets = {i: [] for i in range(num_classes)}
        
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in tqdm(self.train_eval_loader, desc="Extracting", leave=False):
                _, features = self.model(inputs.to(self.device), return_features=True)
                features = features.cpu()
                for cls_idx in labels.unique().tolist():
                    buckets[int(cls_idx)].append(features[labels == cls_idx])
        
        feature_dim = self._get_feature_dim()
        return {
            cls_idx: (torch.cat(chunks) if chunks else torch.empty(0, feature_dim))
            for cls_idx, chunks in buckets.items()
        }
    
    def _extract_features_from_image_paths(self, image_paths, batch_size=64):
        """
        Extract backbone features for a list of generated image files.
        
        Images are batched through the model rather than passed one at a time, which is
        where nearly all of this step's runtime used to go.
        """
        feature_dim = self._get_feature_dim()
        collected = []
        
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(image_paths), batch_size):
                chunk = image_paths[start:start + batch_size]
                tensors = []
                for path in chunk:
                    try:
                        tensors.append(self._preprocess_image(path))
                    except Exception as e:
                        print(f"  Warning: could not read {path}: {e}")
                
                if not tensors:
                    continue
                
                batch = torch.stack(tensors).to(self.device)
                _, features = self.model(batch, return_features=True)
                collected.append(features.cpu())
        
        if not collected:
            return torch.empty(0, feature_dim)
        return torch.cat(collected)
    
    @staticmethod
    def _real_cosine_threshold(reference_features, quantile):
        """
        Fix 4: class-relative acceptance threshold.

        Backbone features are post-ReLU (non-negative), so the cosine to the class prototype
        is always >= 0 and the old "confidence" (cos+1)/2 is always >= 0.5: an absolute
        threshold of 0.55 kept virtually everything. Instead, measure how far the class's own
        REAL training features sit from their prototype and accept a synthetic sample if it is
        at least as close as the q-th quantile of those real cosines.

        Returns (prototype [1, d], threshold) or (None, None) when there is no reference.
        """
        if reference_features is None or len(reference_features) == 0:
            return None, None
        reference = reference_features.float()
        prototype = reference.mean(dim=0, keepdim=True)
        real_cos = F.cosine_similarity(reference, prototype, dim=1)
        threshold = torch.quantile(real_cos, float(quantile)).item() if quantile > 0 else -1.0
        return prototype, threshold
    
    @classmethod
    def _filter_by_prototype_confidence(cls, features, reference_features, quantile,
                                        min_keep_fraction=0.0, label=''):
        """
        Drop features that sit farther from the class prototype than most REAL features do.
        
        Args:
            features: Candidate synthetic features [n, feature_dim]
            reference_features: Real features for the same class, or None to skip filtering
            quantile: Keep samples whose cosine to the prototype is >= this quantile of the
                real features' cosines (0 disables filtering)
        
        Returns:
            (kept_features, mean_cosine_of_kept, threshold)
        """
        prototype, threshold = cls._real_cosine_threshold(reference_features, quantile)
        if prototype is None or quantile <= 0:
            return features, float('nan'), float('nan')
        
        cosines = F.cosine_similarity(features.float(), prototype, dim=1)
        keep = cosines >= threshold
        
        # Floor: if the quantile keeps fewer than min_keep_fraction of the generated set,
        # keep the top-ranked samples by cosine up to that fraction instead. Without it the
        # classes whose real features are tightest (often the tail) lose almost everything.
        floor = int(math.ceil(min_keep_fraction * len(features)))
        if int(keep.sum()) < floor:
            print(f"  {label}: quantile kept {int(keep.sum())}/{len(features)}, below the "
                  f"{min_keep_fraction:.0%} floor; keeping the top {floor} by cosine")
            keep = torch.zeros_like(keep)
            keep[torch.argsort(cosines, descending=True)[:floor]] = True
        
        if not bool(keep.any()):
            return features[:0], float('nan'), threshold
        
        return features[keep], cosines[keep].mean().item(), threshold
    
    def _synthetic_budget(self, cls_idx):
        """
        How many synthetic features to keep for one target class.
        
        Two bounds apply. The class should be lifted to a typical class count and no further,
        since the goal is to remove the imbalance rather than to invert it. And the amount
        added is capped as a multiple of the class's real samples, because those samples are
        all the generator ever saw — past that point extra samples mostly replicate the
        generator's own errors, and the classifier starts fitting those instead of the class.
        """
        ddpm_config = self.config['ddpm']
        real_count = self.samples_per_class[cls_idx]
        
        target = int(np.percentile(self.samples_per_class,
                                   ddpm_config['balance_target_percentile']))
        budget = max(0, target - real_count)
        
        min_floor = int(ddpm_config.get('min_synthetic_floor', 60))
        max_ratio = float(ddpm_config.get('max_synthetic_ratio', 8.0))
        max_cap = max(min_floor, int(max_ratio * real_count))
        budget = min(budget, max_cap)
        
        return min(budget, int(ddpm_config['features_per_class']))
    
    def _get_feature_dim(self):
        """Feature dimension of the current backbone."""
        if hasattr(self.model, 'get_feature_dim'):
            return self.model.get_feature_dim()
        return self.config['model']['feature_dim']
    
    def _get_classifier(self):
        """Return the final linear classifier of the wrapped backbone."""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'fc'):
            return self.model.model.fc
        if hasattr(self.model, 'fc'):
            return self.model.fc
        raise AttributeError("Could not find classifier (.fc) in model")
    
    def _train_and_generate_ddpm_features(self, real_features, target_classes=None):
        """Train DDPM model and generate additional features."""
        if target_classes is None:
            target_classes = list(self.tail_classes)
            if self.config['generation'].get('generate_medium_classes', False):
                target_classes = sorted(list(set(self.tail_classes + getattr(self, 'medium_classes', []))))
        ddpm_config = self.config['ddpm']
        
        # Create training dataset for DDPM from the target classes
        all_features = []
        all_labels = []
        
        for cls_idx in target_classes:
            features = real_features.get(cls_idx)
            if features is None or len(features) == 0:
                continue
            # Augment small classes
            if len(features) < 100:
                repeat = min(5, 100 // len(features) + 1)
                features = features.repeat(repeat, 1)
            all_features.append(features)
            all_labels.extend([cls_idx] * len(features))
        
        if len(all_features) == 0:
            print("  Warning: No features available for DDPM training")
            return {}
        
        all_features = torch.cat(all_features, dim=0)
        all_labels = torch.tensor(all_labels, dtype=torch.long)
        
        ddpm_dataset = FeatureDataset(all_features, all_labels)
        ddpm_loader = DataLoader(
            ddpm_dataset,
            batch_size=min(64, len(ddpm_dataset)),
            shuffle=True
        )
        
        # Initialize DDPM model — auto-detect feature_dim from the model
        actual_feature_dim = self._get_feature_dim()
        ddpm_model = FeatureDDPM(
            feature_dim=actual_feature_dim,
            num_classes=self.config['model']['num_classes'],
            hidden_dim=ddpm_config['hidden_dim'],
            num_layers=ddpm_config['num_layers'],
            num_timesteps=ddpm_config['num_timesteps'],
            beta_schedule=ddpm_config['beta_schedule']
        ).to(self.device)
        
        # Fit the standardization statistics before training: the diffusion process assumes
        # roughly standard-normal data, while these features are post-ReLU activations.
        ddpm_model.set_feature_stats(all_features.to(self.device), non_negative=True)
        
        # Setup optimizer
        optimizer = optim.AdamW(ddpm_model.parameters(), lr=ddpm_config['lr'], weight_decay=0.01)
        
        # Train DDPM
        print("  Training DDPM model...")
        num_epochs = max(1, min(ddpm_config['max_epochs'],
                                ddpm_config['training_steps'] // max(1, len(ddpm_loader))))
        
        for epoch in range(num_epochs):
            avg_loss = train_feature_ddpm(ddpm_model, ddpm_loader, optimizer, self.device, epoch + 1)
            if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:
                print(f"    DDPM Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")
        
        # Class means in raw feature space, used to score how plausible a sample is
        prototypes = {
            cls_idx: real_features[cls_idx].mean(dim=0)
            for cls_idx in target_classes
            if cls_idx in real_features and len(real_features[cls_idx]) > 0
        }
        
        # Generate features for target classes
        print(f"  Generating DDPM features for {len(target_classes)} target classes...")
        ddpm_features = {}
        oversample = max(1.0, float(ddpm_config['oversample_factor']))
        quantile = float(ddpm_config.get('min_confidence_quantile', 0.05))
        min_keep_fraction = float(ddpm_config.get('min_keep_fraction', 0.25))
        
        ddpm_model.eval()
        for cls_idx in target_classes:
            if cls_idx not in prototypes:
                continue
            
            keep_per_class = self._synthetic_budget(cls_idx)
            if keep_per_class <= 0:
                print(f"    Class {cls_idx}: already at the balance target, no features needed")
                continue
            
            num_to_generate = int(keep_per_class * oversample)
            class_label = torch.full((num_to_generate,), cls_idx, dtype=torch.long, device=self.device)
            
            generated, confidences = ddpm_model.sample_with_confidence(
                class_ids=class_label,
                class_prototypes=prototypes,
                device=self.device,
                num_steps=ddpm_config['sampling_steps'],
                batch_size=ddpm_config['sampling_batch_size']
            )
            
            # Keep the most prototype-consistent samples (oversample, then top-k)...
            cosines = F.cosine_similarity(
                generated.float(), prototypes[cls_idx].to(generated.device).float().unsqueeze(0), dim=1)
            order = torch.argsort(cosines, descending=True)
            keep = order[:keep_per_class]
            # ...and of those, only the ones at least as close to the prototype as the q-th
            # quantile of the class's REAL features (Fix 4; see _real_cosine_threshold).
            _, threshold = self._real_cosine_threshold(real_features[cls_idx], quantile)
            if quantile > 0 and threshold is not None:
                passed = keep[cosines[keep] >= threshold]
                # Floor: keep at least min_keep_fraction of the class budget, taking the
                # top-ranked samples by cosine, when the quantile alone would keep fewer.
                floor = int(math.ceil(min_keep_fraction * keep_per_class))
                if len(passed) < floor:
                    print(f"    Class {cls_idx}: quantile kept {len(passed)}/{keep_per_class}, "
                          f"below the {min_keep_fraction:.0%} floor; keeping the top {floor} "
                          f"by cosine")
                    passed = keep[:floor]
                keep = passed
            
            if len(keep) == 0:
                print(f"    Class {cls_idx}: all {num_to_generate} samples below the real-feature "
                      f"q{quantile:.2f} cosine {threshold:.3f} (generated: median "
                      f"{cosines.median().item():.3f}, max {cosines.max().item():.3f}), skipping")
                continue
            
            ddpm_features[cls_idx] = generated[keep].detach().cpu()
            print(f"    Class {cls_idx}: kept {len(keep)}/{num_to_generate} features "
                  f"for {self.samples_per_class[cls_idx]} real samples "
                  f"(cos >= {threshold:.3f}; mean cos {cosines[keep].mean().item():.3f})")
            self.metrics['synthetic_samples_generated'][cls_idx] += int(len(keep))
        
        # Save DDPM model
        ddpm_path = os.path.join(
            self.config['paths']['checkpoint_dir'],
            f"ddpm_round{len(self.metrics['generation_rounds'])}.pt"
        )
        torch.save({
            'model_state_dict': ddpm_model.state_dict(),
            'config': {
                'feature_dim': actual_feature_dim,
                'num_classes': self.config['model']['num_classes'],
                'hidden_dim': ddpm_config['hidden_dim'],
                'num_layers': ddpm_config['num_layers'],
                'num_timesteps': ddpm_config['num_timesteps'],
                'beta_schedule': ddpm_config['beta_schedule']
            }
        }, ddpm_path)
        
        return ddpm_features
    
    @staticmethod
    def _head_flip_stats(reference_head_correct, preds_labels):
        """
        (rate, count) of reference-correct head val samples the current model gets wrong:
        the professor's y_i - y'_i = 0 metric for head classes, as a fraction and a count.

        reference_head_correct: bool [N], True where the reference model (the model the phase
            started from) was correct on a head-class val sample.
        preds_labels: [2, N] predictions (row 0) and labels (row 1) of the current model.
        """
        denom = int(reference_head_correct.sum())
        if denom == 0:
            return 0.0, 0
        wrong = preds_labels[0].ne(preds_labels[1])
        count = int((wrong & reference_head_correct).sum())
        return count / denom, count

    @staticmethod
    def _gate_decision(val_acc, tail_acc, head_acc, flip_rate,
                       best_val_acc, ref_tail_acc, ref_head_acc, max_flip):
        """
        Acceptance gate for a synthetic-stage epoch, on validation numbers only.

        Accept iff val overall > best so far AND tail >= reference tail AND head >= reference
        head AND head flip rate <= max_flip. The flip limit alone is too blunt on small val
        sets (CIFAR-10 has ~114 reference-correct head val samples, so 1% allows ~1 flip);
        the head-accuracy check is what guarantees the head as a whole is not worse.

        Returns (accepted, reason).
        """
        if tail_acc < ref_tail_acc:
            return False, "tail below reference"
        if head_acc < ref_head_acc:
            return False, "head accuracy below reference"
        if flip_rate > max_flip:
            return False, "head flip rate too high"
        if not val_acc > best_val_acc:
            return False, "val overall did not improve"
        return True, "accepted"

    def step6_train_with_synthetic(self, synthetic_features, epochs=5):
        """
        Step 6: the professor's two-phase order, once per round.

          Phase A, generation fit: retrain the classifier on real + synthetic features
            (balanced softmax + anchors on the round's starting model), gated against that
            starting model. Its accepted model is M1.
          Phase B, CSL refinement (training.csl_refine): starting from M1, build a NEW anchor
            set from M1's correct predictions, then fine-tune the classifier with a fresh LDAL
            loss targeting tail + medium classes plus the same anchor terms, gated against
            M1. If no epoch passes, M1 is kept.

        Selection runs on validation only. Test is evaluated once at the end of each phase,
        for the report.
        """
        print("\n" + "="*80)
        print("STEP 6: TRAINING WITH SYNTHETIC DATA (phase A: generation fit, "
              "phase B: CSL refinement)")
        print("="*80)

        training_config = self.config['training']
        num_classes = self.config['model']['num_classes']
        round_idx = len(self.metrics['generation_rounds'])

        # Round start (the model the previous stage returned). The round's top-level deltas,
        # which the early-stop threshold reads, are measured against it.
        _, start_acc, start_class_acc = self._evaluate(split='val')
        start_val = self._group_snapshot(start_acc, start_class_acc)
        test_before = self._snapshot_from_metrics(prefix='test_')

        print("\nPreparing augmented training data...")
        synthetic_x, synthetic_y = [], []
        synthetic_counts = defaultdict(int)
        for cls_idx, features in synthetic_features.items():
            cls_idx = int(cls_idx)
            if features.shape[0] == 0:
                continue
            synthetic_x.append(features.float().view(features.shape[0], -1))
            synthetic_y.append(torch.full((features.shape[0],), cls_idx, dtype=torch.long))
            synthetic_counts[cls_idx] += features.shape[0]
            print(f"  Class {cls_idx}: {features.shape[0]} synthetic samples")
        total_synthetic = sum(synthetic_counts.values())

        def _round_summary(final_val, test_after, phases):
            keys = ['overall', 'tail', 'medium', 'head']
            test_summary = {k: test_after[k] - test_before[k] for k in keys}
            test_summary.update({f'baseline_{k}': test_before[k] for k in keys})
            test_summary.update({f'augmented_{k}': test_after[k] for k in keys})
            summary = {'split': 'val'}
            summary.update({k: final_val[k] - start_val[k] for k in keys})
            summary.update({f'baseline_{k}': start_val[k] for k in keys})
            summary.update({f'augmented_{k}': final_val[k] for k in keys})
            phase_a = phases.get('phase_a') or {}
            summary.update({
                'synthetic_samples': total_synthetic,
                # Kept for compatibility: the phase-A accepted epoch (-1 = start model kept).
                'selected_epoch': phase_a.get('accepted_epoch', -1),
                'head_flip_rate': phase_a.get('final_head_flip_rate', 0.0),
                'head_flip_count': phase_a.get('final_head_flip_count', 0),
                'epoch_log': phase_a.get('epoch_log', []),
                'synthetic_loss': training_config.get('synthetic_loss', 'balanced_softmax'),
                'synthetic_sampler': training_config.get('synthetic_sampler', 'random'),
                'anchor_scope': training_config.get('anchor_scope', 'none'),
                'anchor_set_size': phase_a.get('anchor_set_size', 0),
                'test': test_summary,
            })
            summary.update(phases)
            return summary

        if not synthetic_x:
            print("⚠ No synthetic features available, skipping augmented training")
            return _round_summary(start_val, test_before, {'phase_a': None, 'phase_b': None})

        synthetic_x = torch.cat(synthetic_x)
        synthetic_y = torch.cat(synthetic_y)
        print(f"\nTotal synthetic samples: {total_synthetic}")
        print(f"Total real samples: {len(self.train_loader.dataset)}")

        # Per-class counts of the augmented training set (real + synthetic), for the
        # balanced-softmax prior and the class-balanced sampler (Fix 5).
        augmented_counts = torch.tensor(
            [self.samples_per_class[c] + synthetic_counts.get(c, 0) for c in range(num_classes)],
            dtype=torch.float32)

        freeze_backbone = training_config['freeze_backbone_in_synthetic']
        use_precomputed = freeze_backbone and training_config['precompute_real_features']
        anchor_scope = training_config.get('anchor_scope', 'none')
        if anchor_scope not in ('none', 'head', 'head_and_correct_tail'):
            raise ValueError(f"training.anchor_scope must be 'none', 'head' or "
                             f"'head_and_correct_tail', got {anchor_scope!r}")
        data = {'synthetic_x': synthetic_x, 'synthetic_y': synthetic_y,
                'augmented_counts': augmented_counts, 'use_precomputed': use_precomputed}
        if use_precomputed:
            data['real_x'], data['real_y'] = self._ordered_real_features()

        # ---- Phase A: generation fit ----
        phase_a = self._run_synthetic_phase(
            'A', round_idx, data, epochs=epochs,
            criterion=self._build_synthetic_criterion(augmented_counts),
            lr_scale=training_config['synthetic_lr_scale'],
            anchor_scope=anchor_scope, anchor_tag='')
        phases = {'phase_a': phase_a, 'phase_b': None}

        # ---- Phase B: CSL refinement from M1 ----
        if training_config.get('csl_refine', True):
            if not use_precomputed:
                print("\nPhase B (CSL refinement) needs the precomputed-feature path; skipped.")
                phases['phase_b'] = {'skipped': 'needs precomputed-feature path'}
            else:
                targets = sorted(set(self.tail_classes) | set(self.medium_classes))
                ldal = LDALLossFunc(
                    target_minority_classes=targets, num_classes=num_classes,
                    tau=training_config.get('ldal_tau', 5.0),
                    alpha=training_config.get('ldal_alpha', 1.0),
                    epsilon=training_config.get('ldal_epsilon', 1.0)).to(self.device)
                print(f"\nPhase B loss: fresh LDAL (alpha={training_config.get('ldal_alpha', 1.0)}, "
                      f"targets = {len(targets)} tail + medium classes)")
                phases['phase_b'] = self._run_synthetic_phase(
                    'B', round_idx, data,
                    epochs=int(training_config.get('csl_refine_epochs', 10)),
                    criterion=ldal,
                    lr_scale=float(training_config.get('csl_refine_lr_scale', 0.01)),
                    anchor_scope=anchor_scope, anchor_tag='_csl')

        final_val = (phases['phase_b'] if phases['phase_b'] and 'final_val' in phases['phase_b']
                     else phase_a)['final_val']
        test_after = self._snapshot_from_metrics(prefix='test_')
        summary = _round_summary(final_val, test_after, phases)

        # Short per-round table
        print("\n" + "="*80)
        print(f"ROUND {round_idx} SUMMARY (validation; test at each phase end, report only)")
        print("="*80)
        print(f"{'Model':<22}{'Val':>8}{'Tail':>8}{'Head':>8}{'Flips':>10}{'Epoch':>7}{'Test':>8}")
        print(f"{'Round start':<22}{start_val['overall']:>7.2f}%{start_val['tail']:>7.2f}%"
              f"{start_val['head']:>7.2f}%{'-':>10}{'-':>7}{test_before['overall']:>7.2f}%")
        for name, phase in (('A: generation fit', phases['phase_a']),
                            ('B: CSL refinement', phases['phase_b'])):
            if not phase or 'final_val' not in phase:
                continue
            fv = phase['final_val']
            print(f"{name:<22}{fv['overall']:>7.2f}%{fv['tail']:>7.2f}%{fv['head']:>7.2f}%"
                  f"{phase['final_head_flip_count']:>4}/{phase['head_flip_denominator']:<5}"
                  f"{phase['accepted_epoch']:>7}{phase['test']['overall']:>7.2f}%")
        return summary

    def _run_synthetic_phase(self, phase, round_idx, data, epochs, criterion, lr_scale,
                             anchor_scope, anchor_tag):
        """
        One gated classifier-retraining phase on real + synthetic features.

        The reference is the model at the start of the phase: anchors are its correct real
        training predictions, and the gate compares against its validation numbers. If no
        epoch passes the gate the reference model is restored unchanged. Test is evaluated
        once at the end, for the report.
        """
        training_config = self.config['training']
        freeze_backbone = training_config['freeze_backbone_in_synthetic']
        use_precomputed = data['use_precomputed']
        sampler_mode = training_config.get('synthetic_sampler', 'random')
        label = f"round {round_idx} phase {phase}"

        print("\n" + "-"*80)
        print(f"PHASE {phase} ({'generation fit' if phase == 'A' else 'CSL refinement'})")
        print("-"*80)

        # Reference model on validation, with per-sample predictions for the flip metric.
        _, ref_acc, ref_class_acc, ref_preds = self._evaluate(split='val', return_preds=True)
        ref = self._group_snapshot(ref_acc, ref_class_acc)
        head_set = set(self.head_classes)
        ref_head_correct = ref_preds[0].eq(ref_preds[1]) & torch.tensor(
            [int(y) in head_set for y in ref_preds[1].tolist()], dtype=torch.bool)
        denom = int(ref_head_correct.sum())
        print(f"Reference on validation: overall {ref['overall']:.2f}%, tail {ref['tail']:.2f}%, "
              f"head {ref['head']:.2f}% ({denom} correct head val samples)")

        classifier = self._get_classifier()
        if use_precomputed:
            augmented_loader = self._create_feature_dataloader(
                data['real_x'], data['real_y'], data['synthetic_x'], data['synthetic_y'],
                data['augmented_counts'], sampler_mode)
        else:
            # The anchor set only exists on the precomputed-feature path: there the real
            # samples are fixed vectors with stable indices.
            if anchor_scope != 'none':
                raise NotImplementedError(
                    "The anchor-set regulariser (training.anchor_scope) needs the precomputed-"
                    "feature path (freeze_backbone_in_synthetic and precompute_real_features "
                    "both True). Set training.anchor_scope='none' to use the hybrid path.")
            if sampler_mode != 'random':
                raise NotImplementedError(
                    "training.synthetic_sampler='class_balanced' is only implemented for the "
                    "precomputed-feature path")
            augmented_loader = self._create_hybrid_dataloader(
                TensorDataset(data['synthetic_x'], data['synthetic_y']))

        anchor = None
        if use_precomputed and anchor_scope != 'none':
            anchor = self._build_anchor_set(classifier, data['real_x'], data['real_y'],
                                            anchor_scope, round_idx, tag=anchor_tag)

        for param in self.model.parameters():
            param.requires_grad = not freeze_backbone
        for param in classifier.parameters():
            param.requires_grad = True
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD(
            trainable_params, lr=training_config['lr'] * lr_scale,
            momentum=training_config['momentum'], weight_decay=training_config['weight_decay'])
        print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}"
              f"{' (classifier only)' if freeze_backbone else ''}; lr scale {lr_scale}")

        anchor_T = float(training_config.get('anchor_temperature', 2.0))
        anchor_lambda = float(training_config.get('anchor_lambda', 1.0))
        margin_lambda = float(training_config.get('anchor_margin_lambda', 1.0))
        margin_m = float(training_config.get('anchor_margin', 0.0))
        max_flip = float(training_config.get('max_head_flip_rate', 0.03))
        patience = training_config['synthetic_patience']

        best_val_acc = ref['overall']
        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        best_epoch = -1
        epochs_without_gain = 0
        epoch_log = []

        self.metrics['stage_boundaries'].append({
            'index': len(self.metrics['epoch_accuracies']),
            'label': label,
        })

        for epoch in range(epochs):
            # A frozen backbone must stay in eval mode: updating BatchNorm statistics would
            # shift the feature space the synthetic features were extracted from.
            self.model.eval() if freeze_backbone else self.model.train()
            epoch_loss, anchor_loss_sum, correct, total = 0.0, 0.0, 0, 0

            pbar = tqdm(augmented_loader, desc=f"Phase {phase} epoch [{epoch+1}/{epochs}]")
            for batch in pbar:
                x, labels = batch[0].to(self.device), batch[1].to(self.device)
                sample_idx = batch[2] if len(batch) > 2 else None
                optimizer.zero_grad()

                if x.dim() == 4:  # Images (B, C, H, W)
                    outputs, feature_data = self.model(x, return_features=True)
                    is_real_image_batch = True
                else:  # Features (B, D) go straight to the classifier
                    if x.dim() > 2:
                        x = x.view(x.size(0), -1)
                    # Small feature-space jitter, so real head features keep smooth margins.
                    outputs = classifier(x + torch.randn_like(x) * 0.02)
                    feature_data = x
                    is_real_image_batch = False

                loss = criterion(labels, outputs, epoch)
                if anchor is not None and sample_idx is not None:
                    anchor_term = self._anchor_loss(anchor, sample_idx, outputs, anchor_T,
                                                    anchor_lambda, margin_lambda, margin_m)
                    if anchor_term is not None:
                        loss = loss + anchor_term
                        anchor_loss_sum += anchor_term.item() * labels.size(0)

                loss.backward()
                grad_clip = training_config.get('grad_clip', 1.0)
                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                optimizer.step()

                # Fix 3: prototypes stay real-data-only; with a frozen backbone nothing new.
                if is_real_image_batch and not freeze_backbone:
                    self.memory_manager.update_memory_from_features(labels, feature_data.detach())

                epoch_loss += loss.item() * labels.size(0)
                total += labels.size(0)
                correct += outputs.argmax(1).eq(labels).sum().item()
                pbar.set_postfix({'loss': f'{epoch_loss/total:.3f}',
                                  'acc': f'{100.*correct/total:.1f}%'})

            # Validation (selection only; no test here).
            _, val_acc, class_acc, val_preds = self._evaluate(epoch, split='val', return_preds=True)
            tail_acc = self._group_accuracy(class_acc, self.tail_classes)
            head_acc = self._group_accuracy(class_acc, self.head_classes)
            flip_rate, flip_count = self._head_flip_stats(ref_head_correct, val_preds)
            self._record_evaluation(epoch_loss / max(1, total), val_acc, class_acc)

            accepted, reason = self._gate_decision(
                val_acc, tail_acc, head_acc, flip_rate,
                best_val_acc, ref['tail'], ref['head'], max_flip)
            epoch_log.append({
                'epoch': epoch, 'val_overall': val_acc, 'val_tail': tail_acc,
                'val_head': head_acc, 'head_flip_rate': flip_rate,
                'head_flip_count': flip_count, 'head_flip_denominator': denom,
                'tail_delta_vs_m1': tail_acc - ref['tail'],
                'anchor_loss': anchor_loss_sum / max(1, total),
                'accepted': accepted, 'reason': reason,
            })
            print(f"  Phase {phase} epoch {epoch+1}: val {val_acc:.2f}% (ref {ref['overall']:.2f}), "
                  f"tail {tail_acc:.2f}% ({tail_acc - ref['tail']:+.2f}), "
                  f"head {head_acc:.2f}% ({head_acc - ref['head']:+.2f}), "
                  f"flips {flip_count}/{denom} ({100*flip_rate:.2f}%) -> {reason}")

            if accepted:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_without_gain = 0
                checkpoint_path = os.path.join(
                    self.config['paths']['checkpoint_dir'],
                    f"model_synthetic_round{round_idx}_phase{phase}_acc{val_acc:.2f}_tail{tail_acc:.2f}.pt")
                torch.save({'model_state_dict': self.model.state_dict(), 'epoch': epoch,
                            'phase': phase, 'accuracy': val_acc, 'tail_accuracy': tail_acc,
                            'head_flip_rate': flip_rate}, checkpoint_path)
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= patience:
                    print(f"  No accepted epoch for {patience} epochs; stopping phase {phase}")
                    break

        for param in self.model.parameters():
            param.requires_grad = True

        if training_config['restore_best_synthetic']:
            self.model.load_state_dict(best_state)
            if best_epoch < 0:
                print(f"\nPhase {phase}: no epoch passed the gate; keeping the reference model")
            else:
                print(f"\nPhase {phase}: restored accepted epoch {best_epoch + 1}")

        _, final_acc, final_class_acc, final_preds = self._evaluate(split='val', return_preds=True)
        final_flip, final_flip_count = self._head_flip_stats(ref_head_correct, final_preds)
        self._replace_last_evaluation(final_acc, final_class_acc)
        final_val = self._group_snapshot(final_acc, final_class_acc)
        test_acc, test_class_acc = self._record_stage_test(label)
        test = self._group_snapshot(test_acc, test_class_acc)

        return {
            'reference_val': {k: ref[k] for k in ('overall', 'tail', 'medium', 'head')},
            'final_val': {k: final_val[k] for k in ('overall', 'tail', 'medium', 'head')},
            'test': {k: test[k] for k in ('overall', 'tail', 'medium', 'head')},
            'accepted_epoch': (best_epoch if training_config['restore_best_synthetic']
                               else len(epoch_log) - 1),
            'final_head_flip_rate': final_flip,
            'final_head_flip_count': final_flip_count,
            'head_flip_denominator': denom,
            'anchor_scope': anchor_scope,
            'anchor_set_size': int(anchor['mask'].sum()) if anchor is not None else 0,
            'lr_scale': lr_scale,
            'epochs_run': len(epoch_log),
            'epoch_log': epoch_log,
        }

    def _build_synthetic_criterion(self, augmented_counts):
        """
        Fix 5: loss for the synthetic stage, from training.synthetic_loss.

        The augmented set is still very imbalanced, so plain CE ('ce', the old behaviour)
        re-learns the head prior and undoes LDAL's rebalancing. 'balanced_softmax' (default)
        adds log(class count) to the logits before CE (Ren et al., 2020), which cancels the
        prior of the augmented set. 'ldal' trains with a fresh LDAL instance.
        """
        mode = self.config['training'].get('synthetic_loss', 'balanced_softmax')
        print(f"Synthetic-stage loss: {mode}")

        if mode == 'ce':
            class CEOnlyCriterion(torch.nn.Module):
                def forward(self, labels, outputs, epoch=None):
                    return F.cross_entropy(outputs, labels.view(-1).long())
            return CEOnlyCriterion()

        if mode == 'balanced_softmax':
            log_counts = torch.log(augmented_counts.clamp(min=1.0)).to(self.device)
            class BalancedSoftmaxCriterion(torch.nn.Module):
                def forward(self, labels, outputs, epoch=None):
                    return F.cross_entropy(outputs + log_counts, labels.view(-1).long())
            return BalancedSoftmaxCriterion()

        if mode == 'ldal':
            training = self.config['training']
            num_classes = self.config['model']['num_classes']
            scope = training.get('ldal_target_scope', 'all')
            targets = list(range(num_classes)) if scope == 'all' else list(self.tail_classes)
            return LDALLossFunc(
                target_minority_classes=targets, num_classes=num_classes,
                tau=training.get('ldal_tau', 5.0), alpha=training.get('ldal_alpha', 1.0),
                epsilon=training.get('ldal_epsilon', 1.0)).to(self.device)

        raise ValueError(f"training.synthetic_loss must be 'ce', 'balanced_softmax' or 'ldal', "
                         f"got {mode!r}")

    def _ordered_real_features(self):
        """Real training features and labels as two tensors in a fixed order (by class)."""
        real_features = getattr(self, 'real_features', None)
        if real_features is None:
            real_features = self._extract_real_features()
            self.real_features = real_features
        xs, ys = [], []
        for cls_idx in sorted(real_features):
            features = real_features[cls_idx]
            if len(features) == 0:
                continue
            xs.append(features.float().view(len(features), -1))
            ys.append(torch.full((len(features),), int(cls_idx), dtype=torch.long))
        return torch.cat(xs), torch.cat(ys)

    def _build_anchor_set(self, classifier, real_x, real_y, scope, round_idx, tag=''):
        """
        Fix 6: store M1's correct predictions on the real training features.

        For every real sample M1 classifies correctly (restricted to head classes when
        scope='head'), keep its index, label, M1 logits and top-1 margin. Training then pulls
        the new classifier toward M1's output on exactly these samples.

        A frozen copy of M1's classifier is kept as well: the inputs are fixed feature
        vectors, so it reproduces the stored logits exactly, and evaluating it per batch avoids
        holding an N x C logit matrix on the device (430k x 8142 on iNaturalist).
        """
        import copy
        m1_head = copy.deepcopy(classifier).eval()
        for p in m1_head.parameters():
            p.requires_grad = False

        with torch.no_grad():
            logits = torch.cat([m1_head(real_x[i:i + 4096].to(self.device)).cpu()
                                for i in range(0, len(real_x), 4096)])
        preds = logits.argmax(1)
        correct = preds.eq(real_y)
        if scope == 'head':
            in_scope = torch.tensor([int(y) in set(self.head_classes) for y in real_y.tolist()])
        else:  # 'head_and_correct_tail': correct samples of head, medium and tail classes
            in_scope = torch.ones_like(correct)
        mask = correct & in_scope

        top2 = logits.topk(2, dim=1).values
        margins = top2[:, 0] - top2[:, 1]

        indices = mask.nonzero(as_tuple=True)[0]
        record = {
            'round': round_idx,
            'scope': scope,
            'indices': indices,
            'labels': real_y[indices],
            'margins': margins[indices],
            'num_real': len(real_y),
        }
        # The logits themselves are saved when that is a reasonable size (all CIFAR and
        # ImageNet-LT runs); beyond that the frozen M1 classifier saved alongside reproduces
        # them exactly from the features.
        if len(indices) * logits.shape[1] <= 50_000_000:
            record['logits'] = logits[indices]
        record['m1_classifier_state'] = {k: v.cpu() for k, v in m1_head.state_dict().items()}
        # tag '' for phase A (anchor_set_round{r}.pt), '_csl' for phase B.
        path = os.path.join(self.config['paths']['checkpoint_dir'],
                            f"anchor_set_round{round_idx}{tag}.pt")
        torch.save(record, path)

        per_group = {
            name: int(sum(1 for y in record['labels'].tolist() if y in set(group)))
            for name, group in (('head', self.head_classes), ('medium', self.medium_classes),
                                ('tail', self.tail_classes))
        }
        print(f"Anchor set ({scope}): {len(indices)} of {len(real_y)} real samples "
              f"M1 classifies correctly {per_group}; saved to {path}")

        return {'mask': mask.to(self.device), 'm1_head': m1_head,
                'real_x': real_x}

    def _anchor_loss(self, anchor, sample_idx, outputs, T, kl_lambda, margin_lambda, margin_m):
        """
        Fix 6: anchor regulariser for the anchor samples in a batch.

            kl_lambda * T^2 * KL(softmax(z_M1 / T) || softmax(z / T))
          + margin_lambda * mean relu(m - (z[y_M1] - max_{k != y_M1} z[k]))

        Synthetic samples carry index -1 and are never anchors. The teacher logits come from
        the frozen M1 classifier on the clean (un-jittered) real feature.
        """
        sample_idx = sample_idx.to(self.device)
        is_real = sample_idx >= 0
        if not bool(is_real.any()):
            return None
        rows = is_real.nonzero(as_tuple=True)[0]
        idx = sample_idx[rows]
        sel = anchor['mask'][idx]
        if not bool(sel.any()):
            return None
        rows, idx = rows[sel], idx[sel]

        with torch.no_grad():
            teacher = anchor['m1_head'](anchor['real_x'][idx.cpu()].to(self.device))
        student = outputs[rows]

        kl = F.kl_div(F.log_softmax(student / T, dim=1), F.log_softmax(teacher / T, dim=1),
                      log_target=True, reduction='batchmean') * (T * T)

        y_m1 = teacher.argmax(1)
        target_logit = student.gather(1, y_m1.unsqueeze(1)).squeeze(1)
        others = student.scatter(1, y_m1.unsqueeze(1), float('-inf'))
        margin = target_logit - others.max(1).values
        hinge = F.relu(margin_m - margin).mean()

        # Averaged over anchor rows, then scaled by their share of the batch so the term's
        # weight relative to the main loss does not depend on how many anchors a batch holds.
        share = len(rows) / outputs.size(0)
        return share * (kl_lambda * kl + margin_lambda * hinge)

    def _create_feature_dataloader(self, real_x, real_y, synthetic_x, synthetic_y,
                                   augmented_counts, sampler_mode='random'):
        """
        Build a feature-only loader combining precomputed real features with synthetic ones.

        Valid only while the backbone is frozen: real features are then constant, so there is
        nothing to gain from re-running the backbone on augmented images every epoch.

        Each item is (feature, label, index): real samples carry their position in real_x so
        the anchor set (Fix 6) can be looked up; synthetic samples carry -1.
        """
        features = torch.cat([real_x, synthetic_x])
        labels = torch.cat([real_y, synthetic_y])
        indices = torch.cat([torch.arange(len(real_x)),
                             torch.full((len(synthetic_x),), -1, dtype=torch.long)])
        combined = TensorDataset(features, labels, indices)

        print(f"Augmented dataset size: {len(combined)} feature vectors "
              f"(sampler: {sampler_mode})")

        batch_size = self.config['dataset']['batch_size']
        if sampler_mode == 'class_balanced':
            # Fix 5: every class is drawn equally often; same number of samples per epoch.
            weights = (1.0 / augmented_counts.clamp(min=1.0))[labels]
            sampler = torch.utils.data.WeightedRandomSampler(
                weights.double(), num_samples=len(combined), replacement=True)
            return DataLoader(combined, batch_size=batch_size, sampler=sampler, num_workers=0)
        if sampler_mode != 'random':
            raise ValueError(f"training.synthetic_sampler must be 'random' or 'class_balanced', "
                             f"got {sampler_mode!r}")
        return DataLoader(
            combined,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Tensors already live in memory; workers would only add overhead
        )

    def _create_hybrid_dataloader(self, synthetic_dataset):
        """Create dataloader that combines real images with synthetic features using homogeneous batches."""
        from torch.utils.data import Sampler
        import random

        # Custom Sampler to ensure batches only contain EITHER images OR features
        class HomogeneousBatchSampler(Sampler):
            def __init__(self, data_source, batch_size, split_idx):
                self.data_source = data_source
                self.batch_size = batch_size
                self.split_idx = split_idx
                
                self.num_real = split_idx
                self.num_synthetic = len(data_source) - split_idx

            def __iter__(self):
                real_indices = torch.randperm(self.num_real).tolist()
                syn_indices = [x + self.split_idx for x in torch.randperm(self.num_synthetic).tolist()]
                
                batches = []
                for i in range(0, len(real_indices), self.batch_size):
                    batches.append(real_indices[i:i + self.batch_size])
                
                for i in range(0, len(syn_indices), self.batch_size):
                    batches.append(syn_indices[i:i + self.batch_size])
                
                # Interleave real and synthetic batches
                random.shuffle(batches)
                
                for batch in batches:
                    yield batch

            def __len__(self):
                return (self.num_real + self.batch_size - 1) // self.batch_size + \
                       (self.num_synthetic + self.batch_size - 1) // self.batch_size

        # Combine real dataset with synthetic features dataset
        combined = ConcatDataset([self.train_loader.dataset, synthetic_dataset])
        split_idx = len(self.train_loader.dataset)
        
        batch_sampler = HomogeneousBatchSampler(combined, self.config['dataset']['batch_size'], split_idx)
        
        print(f"Augmented dataset size: {len(combined)}")
        
        return DataLoader(
            combined,
            batch_sampler=batch_sampler,
            num_workers=self.config['dataset']['num_workers']
        )
    
    def run_iterative_improvement(self, max_rounds=3, baseline_only=False):
        """
        Run the complete iterative improvement pipeline.

        With baseline_only (Fix 9) only steps 1-2 run, i.e. plain LDAL (or CSL) training with
        no generation, and the same report is written. That reproduces the baseline under the
        exact same split, backbone, seeds and evaluation protocol as the full pipeline.
        """
        print("\n" + "="*80)
        print("RUNNING " + ("BASELINE ONLY (steps 1-2, no generation)" if baseline_only
                            else "ITERATIVE IMPROVEMENT PIPELINE"))
        print("="*80)
        self.baseline_only = bool(baseline_only)
        if baseline_only:
            max_rounds = 0

        # Step 1: Create imbalanced dataset
        self.step1_create_imbalanced_dataset()

        # Fail fast: load the generation models before the long base training, not after it.
        if max_rounds > 0:
            self._preflight_generation_models()

        # Step 2: Train memory bank
        self.step2_train_memory_bank(
            epochs=self.config['training']['initial_epochs']
        )

        # Iterative improvement rounds
        threshold = self.config['generation']['tail_improvement_threshold']
        early_stop = self.config['generation']['early_stop_on_low_improvement']
        
        for round_idx in range(max_rounds):
            print(f"\n{'='*80}")
            print(f"IMPROVEMENT ROUND {round_idx + 1}/{max_rounds}")
            print(f"{'='*80}")
            
            self.metrics['generation_rounds'].append(round_idx)
            
            # Focus generative models strictly on minority (tail) classes
            # Round 1: Target all minority tail classes
            # Round 2+: Adaptively focus on the weakest tail classes that still need improvement
            if round_idx == 0:
                target_classes = list(self.tail_classes)
                if self.config['generation'].get('generate_medium_classes', False):
                    target_classes = sorted(list(set(self.tail_classes + getattr(self, 'medium_classes', []))))
                print(f"Targeting {len(target_classes)} minority & medium classes for Round 1.")
            else:
                # Rank tail classes by their current VALIDATION accuracy ascending (never test)
                _, _, class_accuracies = self._evaluate(split='val')
                sorted_tail = sorted(self.tail_classes, key=lambda c: class_accuracies.get(c, 0.0))
                # Target the lower half of tail classes that still need the most improvement
                target_classes = sorted_tail[:max(5, len(self.tail_classes) // 2)]
                if self.config['generation'].get('generate_medium_classes', False):
                    sorted_med = sorted(getattr(self, 'medium_classes', []), key=lambda c: class_accuracies.get(c, 0.0))
                    target_classes = sorted(list(set(target_classes + sorted_med[:max(5, len(self.medium_classes) // 3)])))
                print(f"\nAdaptive Focus for Round {round_idx + 1}: targeting {len(target_classes)} weakest tail & medium classes:")
                for c in target_classes:
                    tag = 'MEDIUM' if hasattr(self, 'medium_classes') and c in self.medium_classes else 'TAIL'
                    print(f"  Class {c} ({self.class_names[c]} [{tag}]): {class_accuracies.get(c, 0.0):.2f}%")
            
            # Step 3: Generate prompts
            prompts = self.step3_generate_prompts(target_classes=target_classes)
            
            # Step 4: Generate images
            images = self.step4_generate_images(prompts)
            
            # Step 5: Extract features (including DDPM)
            features = self.step5_extract_features(images, target_classes=target_classes)
            
            # Step 6: Train with synthetic data
            improvement = self.step6_train_with_synthetic(
                features, 
                epochs=self.config['training']['synthetic_epochs']
            )
            
            improvement['round'] = round_idx
            self.metrics['round_summaries'].append(improvement)
            
            # Check improvement threshold (validation deltas; test is never consulted)
            if improvement['overall'] < threshold and improvement['tail'] < threshold:
                print(f"\nImprovement below threshold "
                      f"(Overall: {improvement['overall']:+.2f} pp, Tail: {improvement['tail']:+.2f} pp < {threshold:.1f} pp)")
                if early_stop:
                    print("Stopping iterative improvement.")
                    break
                print("Continuing anyway (early_stop_on_low_improvement is disabled).")
        
        # Fix 7: choose the logit-adjustment strength on validation, then report test with it.
        self._select_logit_adjustment()

        # Generate final report
        self._generate_final_report()

    def _group_snapshot(self, acc, class_acc):
        """overall / group / per-class accuracy dict from one evaluation."""
        return {
            'overall': acc,
            'tail': self._group_accuracy(class_acc, self.tail_classes),
            'medium': self._group_accuracy(class_acc, self.medium_classes),
            'head': self._group_accuracy(class_acc, self.head_classes),
            'per_class': dict(class_acc),
        }

    def _select_logit_adjustment(self):
        """
        Fix 7: validation-tuned post-hoc logit adjustment of the final model.

        outputs - tau * log(prior), prior = REAL training class counts. tau is picked from
        training.logit_adjustment_grid by VALIDATION overall accuracy (ties keep the smaller
        tau), and test is then reported both with that tau and with tau = 0. An explicit
        training.logit_adjustment_tau > 0 in the config keeps overriding the search, as before.
        """
        print("\n" + "="*80)
        print("LOGIT ADJUSTMENT (tau chosen on validation)")
        print("="*80)
        configured = float(self.config['training'].get('logit_adjustment_tau', 0.0))
        result = {'source': None, 'val_grid': {}}

        if configured > 0:
            selected = configured
            result['source'] = 'config'
            print(f"  training.logit_adjustment_tau = {configured} is set; skipping the search")
        else:
            grid = [float(t) for t in self.config['training'].get(
                'logit_adjustment_grid', [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])]
            if 0.0 not in grid:
                grid = [0.0] + grid
            val_results = self._evaluate_tau_grid('val', grid)
            selected, best = 0.0, -1.0
            for tau in grid:
                acc = val_results[tau][0]
                result['val_grid'][str(tau)] = acc
                print(f"  tau={tau:<5} val overall {acc:.2f}%")
                if acc > best + 1e-9:
                    selected, best = tau, acc
            result['source'] = 'val_grid'
            result['val_selected'] = self._group_snapshot(*val_results[selected])
            result['val_no_la'] = self._group_snapshot(*val_results[0.0])

        test_results = self._evaluate_tau_grid('test', sorted({0.0, selected}))
        result['tau_selected'] = selected
        result['test_selected'] = self._group_snapshot(*test_results[selected])
        result['test_no_la'] = self._group_snapshot(*test_results[0.0])
        self.logit_adjustment_result = result
        self.config['training']['logit_adjustment_tau_selected'] = selected
        print(f"  Selected tau = {selected}: test overall {result['test_selected']['overall']:.2f}% "
              f"(tau 0: {result['test_no_la']['overall']:.2f}%)")
        return result

    def _select_underperforming_classes(self, max_classes=None):
        """
        Dynamically identify classes that need synthetic support the most.
        Evaluates current validation accuracy and selects the lowest-performing classes
        across the dataset (focusing on lagging medium and stubborn tail classes).
        """
        if max_classes is None:
            max_classes = len(self.tail_classes)
            
        _, _, class_accuracies = self._evaluate(split='val')
        num_classes = self.config['model']['num_classes']
        
        # Rank all classes by validation accuracy ascending
        ranked = sorted(range(num_classes), key=lambda c: class_accuracies.get(c, 0.0))
        
        # Prefer classes that are tail or medium, or any severely struggling head class
        # (accuracy < 60%) to avoid wasting generation budget on already well-learned head classes
        selected = []
        for c in ranked:
            acc = class_accuracies.get(c, 0.0)
            if c not in self.head_classes or acc < 60.0:
                selected.append(c)
            if len(selected) >= max_classes:
                break
                
        # Fallback if fewer than max_classes matched
        if len(selected) < max_classes:
            for c in ranked:
                if c not in selected:
                    selected.append(c)
                if len(selected) >= max_classes:
                    break
                    
        return selected
    
    def _get_average_tail_accuracy(self):
        """Calculate average accuracy across tail classes."""
        if self.metrics['tail_group_accuracies']:
            return self.metrics['tail_group_accuracies'][-1]
        return 0.0
    
    def _preprocess_image(self, image):
        """
        Preprocess a generated image so the backbone sees it exactly as training data.
        
        Diffusion output is much larger than the training resolution, so it is resized and
        normalized with the same statistics as the dataset; feeding it in any other scale
        would put its features in a different part of the space from the real ones.
        """
        from PIL import Image
        
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        image_size = self.config['dataset']['image_size']
        mean, std = get_normalization(self.config['dataset']['name'])
        
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        
        return transform(image)
    
    def _save_checkpoint(self, epoch, accuracy, synthetic=False):
        """
        Save the model checkpoint, keeping only the most recent of each kind.

        Validation accuracy improves many times over a long run, and each ResNet-50 checkpoint
        is ~100MB, so retaining every improvement filled the disk on the large benchmarks. Only
        the latest is kept, which is all the pipeline ever reloads. A write failure warns rather
        than aborting: losing a checkpoint must not throw away hours of completed training.
        """
        prefix = "synthetic_" if synthetic else ""
        checkpoint_path = os.path.join(
            self.config['paths']['checkpoint_dir'],
            f"{prefix}model_epoch{epoch}_acc{accuracy:.2f}.pt"
        )
        
        # torch.save raises RuntimeError (from PytorchStreamWriter), not OSError, when a write
        # fails partway — which is what a transient full on a shared disk looks like. Both are
        # caught so a failed diagnostic checkpoint warns instead of killing a multi-day run. A
        # partial file may be left behind, so it is removed before we give up on it.
        try:
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'accuracy': accuracy,
                'config': self.config
            }, checkpoint_path)
        except (OSError, RuntimeError) as error:
            print(f"  Warning: could not save checkpoint ({error}); continuing training")
            if os.path.exists(checkpoint_path):
                try:
                    os.remove(checkpoint_path)
                except OSError:
                    pass
            return
        
        # Delete the previously kept checkpoint only now that the new one is safely written, so
        # an interrupted save never leaves zero checkpoints on disk.
        if not hasattr(self, '_last_checkpoint_paths'):
            self._last_checkpoint_paths = {}
        previous = self._last_checkpoint_paths.get(prefix)
        if previous and previous != checkpoint_path and os.path.exists(previous):
            try:
                os.remove(previous)
            except OSError:
                pass
        self._last_checkpoint_paths[prefix] = checkpoint_path
        
        print(f"  Checkpoint saved: {checkpoint_path}")
    
    @staticmethod
    def _remove_checkpoint_group(pt_path):
        """Delete a memory-bank .pt along with the summary/stats JSON written beside it."""
        for path in (pt_path, pt_path.replace('.pt', '_summary.json'),
                     pt_path.replace('.pt', '_stats.json')):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
    
    def _save_memory_bank(self, epoch):
        """
        Save the memory bank, keeping only the most recent.

        Each save is num_classes x capacity x feature_dim floats — about 1.6GB on
        iNaturalist-2018 — and the 5-epoch cadence over a long run accumulates enough of these
        to fill the disk. The intermediate banks are diagnostic and never reloaded mid-run, so
        only the latest is retained.
        """
        # As in _save_checkpoint, a partial write surfaces as RuntimeError from torch.save,
        # while the companion JSON writes raise OSError; both must leave the run running. Any
        # half-written file is cleared so it cannot be mistaken for a complete bank later.
        try:
            memory_path = self.memory_manager.save_memory(epoch, prefix="memory_bank")
        except (OSError, RuntimeError) as error:
            print(f"  Warning: could not save memory bank ({error}); continuing training")
            partial = os.path.join(self.memory_manager.save_dir,
                                   f"memory_bank_step_{epoch}.pt")
            self._remove_checkpoint_group(partial)
            return
        
        previous = getattr(self, '_last_memory_path', None)
        if previous and previous != memory_path:
            self._remove_checkpoint_group(previous)
        self._last_memory_path = memory_path
        
        print(f"  Memory bank saved: {memory_path}")
    
    def _save_tail_analysis(self, analysis):
        """Save tail class analysis."""
        analysis_path = os.path.join(
            self.config['paths']['results_dir'],
            f"tail_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(analysis_path, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        print(f"  Tail analysis saved: {analysis_path}")
    
    def _generate_final_report(self):
        """Generate comprehensive final report."""
        print("\n" + "="*80)
        print("GENERATING FINAL REPORT")
        print("="*80)
        
        # Headline numbers are TEST accuracies of the models chosen on validation. The
        # validation numbers that drove those choices are reported alongside under
        # `summary_val`, so the two can be told apart and compared.
        val_baseline = self.baseline_snapshot or {}
        baseline = val_baseline.get('test', {})
        baseline_per_class = baseline.get('per_class', {})
        val_baseline_per_class = val_baseline.get('per_class', {})
        
        final_test = self._snapshot_from_metrics(prefix='test_')
        final_val = self._snapshot_from_metrics(prefix='')
        
        # Fix 7: the headline uses the validation-selected logit adjustment; the tau = 0
        # numbers are kept alongside (summary_no_la, final_accuracies_no_la) so the effect of
        # the adjustment can be separated from the effect of the method.
        la = getattr(self, 'logit_adjustment_result', None)
        final_test_la = la['test_selected'] if la else final_test
        final_test_no_la = la['test_no_la'] if la else final_test
        
        def _summary(before, after):
            keys = [('overall', 'overall'), ('head_group', 'head'),
                    ('medium_group', 'medium'), ('tail_group', 'tail')]
            return {
                'before_synthetic': {k: before.get(src, 0.0) for k, src in keys},
                'after_synthetic': {k: after.get(src, 0.0) for k, src in keys},
                'delta': {k: after.get(src, 0.0) - before.get(src, 0.0) for k, src in keys},
            }
        
        report = {
            'configuration': self.config,
            'mode': 'baseline_only' if getattr(self, 'baseline_only', False) else 'full_pipeline',
            'logit_adjustment_tau_selected': la['tau_selected'] if la else
                float(self.config['training'].get('logit_adjustment_tau', 0.0)),
            'logit_adjustment': ({k: v for k, v in la.items()
                                  if k in ('source', 'tau_selected', 'val_grid')} if la else None),
            'evaluation_protocol': {
                'selection_split': 'val',
                'reported_split': 'test',
                'val_images': len(self.val_loader.dataset) if getattr(self, 'val_loader', None) else 0,
                'test_images': len(self.test_loader.dataset) if getattr(self, 'test_loader', None) else 0,
                'note': ('summary and final_accuracies are test accuracies of the models '
                         'selected on validation, with the validation-selected logit '
                         'adjustment tau; summary_no_la / final_accuracies_no_la are the same '
                         'at tau = 0; summary_val holds the validation accuracies the '
                         'selections were made on. Test is evaluated only at stage ends.'),
            },
            'metrics': {
                'total_rounds': len(self.metrics['generation_rounds']),
                'synthetic_samples_generated': {
                    str(k): int(v) for k, v in self.metrics['synthetic_samples_generated'].items()
                },
                'final_accuracies': {},
                'final_accuracies_no_la': {},
                'final_val_accuracies': {},
                'samples_per_class': {
                    self.class_names[i]: int(c) for i, c in enumerate(self.samples_per_class)
                }
            },
            # Everything is measured against the state of the model after initial training and
            # before any synthetic data, which is the comparison the method is claiming.
            'summary': _summary(baseline, final_test_la),
            'summary_no_la': _summary(baseline, final_test_no_la),
            'summary_val': _summary(val_baseline, final_val),
            'round_summaries': self.metrics['round_summaries'],
            'improvements': {}
        }
        
        # Per-class improvements over the pre-synthesis baseline
        for cls_idx in range(self.config['model']['num_classes']):
            accs = self.metrics['test_class_accuracies'].get(cls_idx, [])
            val_accs = self.metrics['class_accuracies'].get(cls_idx, [])
            if not accs:
                continue
            
            initial = baseline_per_class.get(cls_idx, accs[0])
            final = final_test_no_la['per_class'].get(cls_idx, accs[-1])
            final_la = final_test_la['per_class'].get(cls_idx, final)
            val_initial = val_baseline_per_class.get(cls_idx, val_accs[0] if val_accs else 0.0)
            val_final = val_accs[-1] if val_accs else 0.0
            group = 'tail' if cls_idx in self.tail_classes else 'head' if cls_idx in self.head_classes else 'medium'
            
            report['improvements'][self.class_names[cls_idx]] = {
                'group': group,
                'initial': initial,
                'final': final,
                'improvement': final - initial,
                'final_la': final_la,
                'val_initial': val_initial,
                'val_final': val_final,
            }
            report['metrics']['final_accuracies'][self.class_names[cls_idx]] = final_la
            report['metrics']['final_accuracies_no_la'][self.class_names[cls_idx]] = final
            report['metrics']['final_val_accuracies'][self.class_names[cls_idx]] = val_final
        
        # Save report
        report_path = os.path.join(
            self.config['paths']['results_dir'],
            f"final_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Print summary
        print("\nFINAL RESULTS SUMMARY:")
        print("-"*66)
        print(f"Total improvement rounds: {report['metrics']['total_rounds']}")
        if self.metrics['synthetic_samples_generated']:
            print("Synthetic samples generated:")
            for cls_idx, count in sorted(self.metrics['synthetic_samples_generated'].items()):
                print(f"  {self.class_names[int(cls_idx)]}: {count} samples")
        
        tau_sel = report['logit_adjustment_tau_selected']
        for title, summary in [(f'TEST, logit adjustment tau={tau_sel} (reported)', report['summary']),
                               ('TEST, tau=0 (no logit adjustment)', report['summary_no_la']),
                               ('VALIDATION, tau=0 (used for selection)', report['summary_val'])]:
            print(f"\n{title}")
            print(f"{'Group':<12}{'Before':>12}{'After':>12}{'Change':>12}")
            for label, key in [('Overall', 'overall'), ('Head', 'head_group'), ('Medium', 'medium_group'), ('Tail', 'tail_group')]:
                print(f"{label:<12}{summary['before_synthetic'][key]:>11.2f}%"
                      f"{summary['after_synthetic'][key]:>11.2f}%"
                      f"{summary['delta'][key]:>+11.2f}")
        
        print("\nPer-class TEST change (before → after synthetic training):")
        for cls_name, data in report['improvements'].items():
            print(f"  {cls_name:<12} [{data['group']:>6}]: "
                  f"{data['initial']:6.2f}% → {data['final']:6.2f}% ({data['improvement']:+.2f} pp)")
        
        print(f"\nFull report saved to: {report_path}")
        
        # Generate visualization
        self._plot_results()
    
    def _plot_results(self):
        """Generate visualization plots."""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Training progress
        ax = axes[0, 0]
        epochs = range(1, len(self.metrics['epoch_losses']) + 1)
        ax.plot(epochs, self.metrics['epoch_losses'], label='Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss Progress')
        ax.legend()
        ax.grid(True)
        
        # Plot 2: Overall vs group accuracy, with stage boundaries marked
        ax = axes[0, 1]
        ax.plot(epochs, self.metrics['epoch_accuracies'], label='Overall (val)', linewidth=2)
        test_points = self.metrics.get('test_points', [])
        if test_points:
            ax.scatter([p['index'] + 1 for p in test_points], [p['overall'] for p in test_points],
                       marker='*', s=120, color='black', zorder=5, label='Test (stage ends)')
        if self.metrics['tail_group_accuracies']:
            ax.plot(epochs, self.metrics['tail_group_accuracies'], label='Tail group', linewidth=2)
        if self.metrics['head_group_accuracies']:
            ax.plot(epochs, self.metrics['head_group_accuracies'], label='Head group', linewidth=2)
        self._mark_stages(ax)
        ax.set_xlabel('Evaluation')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Accuracy Progress (groups on validation)')
        ax.legend()
        ax.grid(True)
        
        # Plot 3: Tail class accuracy evolution
        ax = axes[1, 0]
        for cls_idx in self.tail_classes:
            accs = self.metrics['test_class_accuracies'].get(cls_idx, [])
            if accs:
                ax.plot(range(1, len(accs) + 1), accs, label=self.class_names[cls_idx])
        self._mark_stages(ax)
        ax.set_xlabel('Evaluation')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Tail Class Test Accuracy Evolution')
        ax.legend()
        ax.grid(True)
        
        # Plot 4: Per-class accuracy before vs after synthetic training
        ax = axes[1, 1]
        num_classes = self.config['model']['num_classes']
        baseline_per_class = (self.baseline_snapshot or {}).get('test', {}).get('per_class', {})
        
        class_labels = [self.class_names[i] for i in range(num_classes)]
        before = []
        after = []
        colors = []
        
        for cls_idx in range(num_classes):
            accs = self.metrics['test_class_accuracies'].get(cls_idx, [])
            final = accs[-1] if accs else 0.0
            after.append(final)
            before.append(baseline_per_class.get(cls_idx, accs[0] if accs else 0.0))
            colors.append('red' if cls_idx in self.tail_classes
                          else 'green' if cls_idx in self.head_classes else 'blue')
        
        positions = np.arange(num_classes)
        ax.bar(positions - 0.2, before, width=0.4, color='lightgray', label='Before synthetic')
        ax.bar(positions + 0.2, after, width=0.4, color=colors, label='After synthetic')
        ax.set_xticks(positions)
        ax.set_xticklabels(class_labels, rotation=45, ha='right')
        ax.set_xlabel('Class')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Class-wise Test Accuracy: Before vs After Synthetic Training')
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightgray', label='Before synthetic'),
            Patch(facecolor='green', label='Head (after)'),
            Patch(facecolor='blue', label='Medium (after)'),
            Patch(facecolor='red', label='Tail (after)')
        ]
        ax.legend(handles=legend_elements, fontsize=8)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(
            self.config['paths']['results_dir'],
            f"results_visualization_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        )
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)
        
        print(f"Visualization saved to: {plot_path}")
    
    def _mark_stages(self, ax):
        """Draw vertical markers where the pipeline switched stages."""
        for boundary in self.metrics['stage_boundaries']:
            if boundary['index'] <= 0:
                continue
            ax.axvline(boundary['index'] + 0.5, color='gray', linestyle='--', alpha=0.6)
            ax.annotate(boundary['label'], xy=(boundary['index'] + 0.5, ax.get_ylim()[0]),
                        rotation=90, fontsize=7, va='bottom', ha='right', color='gray')


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Memory-Conditioned Diffusion Model Orchestrator'
    )
    
    # Defaults are None so that "not passed" is distinguishable from "passed the default
    # value". Anything explicitly passed overrides the config file; anything omitted leaves
    # the file (or the built-in default) alone.
    parser.add_argument('--config', type=str, default=None,
                       help='Path to configuration file (JSON)')
    parser.add_argument('--rounds', type=int, default=3,
                       help='Maximum number of improvement rounds')
    parser.add_argument('--arch', choices=ARCHITECTURE_CHOICES, default=None,
                       help='Backbone override (default: config value)')
    parser.add_argument('--dataset',
                       choices=['cifar10', 'cifar100', 'imagenet_lt', 'inaturalist'],
                       default=None, help='Long-tailed benchmark to run on')
    parser.add_argument('--imbalance-ratio', type=int, default=None,
                       help='Imbalance ratio (n_max / n_min) of the long-tailed training set')
    parser.add_argument('--initial-epochs', type=int, default=None,
                       help='Number of epochs for initial training')
    parser.add_argument('--synthetic-epochs', type=int, default=None,
                       help='Number of epochs for synthetic training')
    parser.add_argument('--use-ddpm', dest='use_ddpm', action='store_true', default=None,
                       help='Enable DDPM-based feature generation')
    parser.add_argument('--no-ddpm', dest='use_ddpm', action='store_false',
                       help='Disable DDPM-based feature generation')
    parser.add_argument('--no-stable-diffusion', dest='use_sd', action='store_false', default=None,
                       help='Skip Stable Diffusion image synthesis (feature-space DDPM only)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for weight init and shuffling (default: config value)')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU device ID to use')
    parser.add_argument('--baseline-only', action='store_true',
                       help='Run steps 1-2 only (the LDAL/CSL baseline, no generation) and '
                            'write the same report, for an apples-to-apples comparison')
    
    args = parser.parse_args()
    
    # Set GPU
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    
    # Load configuration file if given; missing keys fall back to the defaults
    config = None
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
    
    # Selecting a dataset also fixes the class count, so apply it before the model is built
    # rather than through the override loop below.
    if args.dataset:
        num_classes = get_num_classes(args.dataset)
        # Resolution is cleared along with the name: a config saved for one dataset records a
        # concrete image_size, which would otherwise be carried over to the other one.
        config = merge_config({
            'dataset': {'name': args.dataset, 'num_classes': num_classes,
                        'image_size': None},
            'model': {'num_classes': num_classes}
        }, base=merge_config(config))
        print(f"Config override: dataset.name = {args.dataset} ({num_classes} classes)")
    
    # The seed has to be in place before construction, since the orchestrator seeds the global
    # generators there — applying it through the override loop below would be too late.
    if args.seed is not None:
        config = merge_config({'seed': args.seed}, base=merge_config(config))
        print(f"Config override: seed = {args.seed}")
    
    # Initialize orchestrator
    orchestrator = MemoryConditionedOrchestrator(config)
    
    # Apply explicit command-line overrides
    overrides = [
        ('model', 'architecture', args.arch),
        ('dataset', 'imbalance_ratio', args.imbalance_ratio),
        ('training', 'initial_epochs', args.initial_epochs),
        ('training', 'synthetic_epochs', args.synthetic_epochs),
        ('ddpm', 'enabled', args.use_ddpm),
        ('generation', 'use_stable_diffusion', args.use_sd),
    ]
    for section, key, value in overrides:
        if value is not None:
            orchestrator.config[section][key] = value
            print(f"Config override: {section}.{key} = {value}")
    
    # Run the complete pipeline. The exit status has to reflect what happened: a long run
    # launched from a script and left unattended must not report success after failing.
    try:
        orchestrator.run_iterative_improvement(max_rounds=args.rounds,
                                               baseline_only=args.baseline_only)
        print("\n" + "="*80)
        print("ORCHESTRATOR COMPLETED SUCCESSFULLY!")
        print("="*80)
        return 0
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        return 130
    except Exception as e:
        print(f"\n\nError occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())