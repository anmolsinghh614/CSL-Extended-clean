"""CIFAR-10 IR100 split: train / val / test disjoint, val balanced."""
import os
from collections import Counter

import numpy as np
import pytest

from tests.conftest import REPO_ROOT

DATA_DIR = os.path.join(REPO_ROOT, 'data')


@pytest.mark.skipif(not os.path.isdir(os.path.join(DATA_DIR, 'cifar-10-batches-py')),
                    reason='CIFAR-10 not downloaded')
def test_cifar10_ir100_split_disjoint_and_val_balanced():
    from dataloaders.cifar_lt_loader import get_cifar_lt_loaders
    bundle = get_cifar_lt_loaders('cifar10', batch_size=64, imbalance_ratio=100,
                                  num_workers=0, data_dir=DATA_DIR, seed=42)
    train = set(bundle['selected_indices'])
    val = bundle['val_indices']
    assert len(val) == len(set(val)), 'duplicate val indices'
    assert train.isdisjoint(val), 'val overlaps the LT training subset'

    # Test images come from CIFAR's separate test split, a different index space; check the
    # loaders point at different underlying datasets.
    test_ds = bundle['test_loader'].dataset
    val_ds = bundle['val_loader'].dataset
    assert getattr(test_ds, 'train', None) is False
    assert getattr(getattr(val_ds, 'dataset', val_ds), 'train', None) is True

    targets = np.asarray(val_ds.dataset.targets)
    counts = Counter(int(targets[i]) for i in val)
    assert len(counts) == 10
    assert len(set(counts.values())) == 1, f'val not balanced: {counts}'

    # The LT profile is still exponential with IR ~100.
    spc = bundle['samples_per_class']
    assert spc[0] / spc[-1] == pytest.approx(100, rel=0.05)
