"""
Long-tailed CIFAR-10 / CIFAR-100 loaders.

Single entry point for the imbalanced CIFAR benchmarks so that this pipeline and the
baselines it is compared against see exactly the same data. The exponential class-count
profile and the 32x32 transforms follow the standard long-tailed CIFAR protocol used by the
published CIFAR-10-LT and CIFAR-100-LT results.

Alongside the usual train and test loaders this returns a deterministic view of the *training*
subset: the memory bank, exemplar selection and feature extraction all need the training
images without random crops and flips, otherwise the features they compare are drawn from
different augmentations of the same image.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Both benchmarks are trained at the native 32x32 with per-dataset channel statistics, which
# is the protocol the published CIFAR-10-LT and CIFAR-100-LT accuracies are measured under
# (LDAM-DRW -> AREA -> LDAL all share it).
#
# An earlier revision upsampled CIFAR-100 to 224x224 with a plain (0.5, 0.5) rescale, copied
# from `Legacy dataloaders/cifar_100_loader.py`. That file only ever defined transforms, and
# the resolution it implies costs a great deal of compute while adding no information: a
# 32x32 image resized to 224x224 carries the same content, and training a large backbone on
# it from scratch on ~10.8k images lands well below the published cross-entropy baseline.
CIFAR10_STATS = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
CIFAR100_STATS = ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))

DATASET_SPECS = {
    'cifar10': {
        'cls': datasets.CIFAR10,
        'num_classes': 10,
        'stats': CIFAR10_STATS,
        'image_size': 32,
        'val_per_class': 50,
    },
    'cifar100': {
        'cls': datasets.CIFAR100,
        'num_classes': 100,
        'stats': CIFAR100_STATS,
        'image_size': 32,
        'val_per_class': 20,
    },
}


def _normalize_name(name):
    key = str(name).lower().replace('-', '').replace('_', '').replace(' ', '')
    if key in ('cifar10', 'cifar10lt'):
        return 'cifar10'
    if key in ('cifar100', 'cifar100lt'):
        return 'cifar100'
    raise ValueError(f"Unsupported dataset {name!r}; expected 'cifar10' or 'cifar100'")


def get_normalization(dataset):
    """Normalization mean and std used for one CIFAR variant."""
    return DATASET_SPECS[_normalize_name(dataset)]['stats']


def get_num_classes(dataset):
    """Number of classes in one CIFAR variant."""
    return DATASET_SPECS[_normalize_name(dataset)]['num_classes']


def get_default_image_size(dataset):
    """Input resolution the CSL baseline used for one CIFAR variant."""
    return DATASET_SPECS[_normalize_name(dataset)]['image_size']


def build_transforms(dataset, image_size=None):
    """
    Training and evaluation transforms for one CIFAR variant.

    At the native 32x32 the standard long-tail recipe applies (pad-and-crop plus horizontal
    flip) and evaluation is undistorted. The resize branch exists only for deliberate
    deviations from the benchmark, where `image_size` is passed explicitly.
    """
    name = _normalize_name(dataset)
    if image_size is None:
        image_size = DATASET_SPECS[name]['image_size']

    if image_size == 32:
        train_ops = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        eval_ops = []
        mean, std = DATASET_SPECS[name]['stats']
        normalize = transforms.Normalize(mean, std)
    else:
        train_ops = [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1),
        ]
        eval_ops = [transforms.Resize((image_size, image_size))]
        # Exact author notebook setup for 224x224 upscaled CIFAR: (0.5, 0.5, 0.5)
        normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))

    transform_train = transforms.Compose(train_ops + [transforms.ToTensor(), normalize])
    transform_eval = transforms.Compose(eval_ops + [transforms.ToTensor(), normalize])
    return transform_train, transform_eval


def compute_samples_per_class(num_classes, img_max, imbalance_ratio):
    """
    Exponential long-tail profile: n_k = n_max * ratio^(-k / (C-1)).

    Class 0 keeps all its images and the last class keeps 1/ratio of them, which is the
    convention the CSL results are reported against.
    """
    if imbalance_ratio <= 1:
        return [img_max] * num_classes

    return [
        max(1, int(img_max * (imbalance_ratio ** (-cls_idx / (num_classes - 1)))))
        for cls_idx in range(num_classes)
    ]


def make_imbalanced_indices(targets, num_classes, imbalance_ratio, seed=42):
    """Pick the indices that make up the long-tailed training subset."""
    targets = np.asarray(targets)
    class_indices = {cls: np.flatnonzero(targets == cls) for cls in range(num_classes)}

    img_max = max(len(idx) for idx in class_indices.values())
    counts = compute_samples_per_class(num_classes, img_max, imbalance_ratio)

    rng = np.random.RandomState(seed)
    selected = []
    for cls_idx in range(num_classes):
        available = class_indices[cls_idx]
        take = min(counts[cls_idx], len(available))
        selected.extend(rng.choice(available, size=take, replace=False).tolist())
        counts[cls_idx] = take

    return selected, counts


def make_validation_indices(targets, num_classes, train_indices, val_per_class, seed=42,
                            max_train_fraction=0.1):
    """
    Pick a balanced validation set, preferring CIFAR training images the LT subset did not use.

    Why not split validation off the long-tailed training set, as the author notebook does:
    at imbalance 100 the CIFAR-100 tail classes keep only 5 training images, so any held-out
    share would strip them of the very images the method is trying to make the most of, and
    a 1-image-per-class val set would be too noisy to select on. The LT subset uses ~12k of
    CIFAR's 50k training images, so almost every class has hundreds or thousands of unused
    images, and val is drawn from those. Val stays balanced like the test set and disjoint
    from it (test images come from CIFAR's separate test split and are never touched here).

    The one exception is the largest class: the exponential profile keeps *all* of its images
    (5000 for CIFAR-10, 500 for CIFAR-100), so it has nothing left over. For such a class only
    the shortfall is taken out of its training images (CIFAR-10: 5000 -> 4950, CIFAR-100:
    500 -> 480). This is refused if it would remove more than `max_train_fraction` of the
    class, so a tail class can never lose training images to validation.

    Returns (val_indices, removed_from_train).
    """
    targets = np.asarray(targets)
    in_train = set(int(i) for i in train_indices)
    # A separate stream from the one that chose the LT subset.
    rng = np.random.RandomState(seed + 1)

    val, removed = [], []
    for cls_idx in range(num_classes):
        members = np.flatnonzero(targets == cls_idx)
        leftover = np.array([i for i in members if int(i) not in in_train], dtype=np.int64)
        trained = np.array([i for i in members if int(i) in in_train], dtype=np.int64)
        take_left = min(val_per_class, len(leftover))
        shortfall = val_per_class - take_left
        if shortfall > max_train_fraction * len(trained):
            raise ValueError(
                f"Class {cls_idx} has only {len(leftover)} CIFAR training images outside the "
                f"long-tailed subset; filling val_per_class={val_per_class} would remove "
                f"{shortfall} of its {len(trained)} training images. Lower "
                f"dataset.val_per_class (this happens when imbalance_ratio is close to 1)."
            )
        if take_left:
            val.extend(rng.choice(leftover, size=take_left, replace=False).tolist())
        if shortfall:
            moved = rng.choice(trained, size=shortfall, replace=False).tolist()
            val.extend(moved)
            removed.extend(moved)
    return [int(i) for i in val], [int(i) for i in removed]


def get_cifar_lt_loaders(dataset='cifar10', batch_size=128, imbalance_ratio=100,
                         num_workers=4, data_dir='./data', image_size=None, seed=42,
                         val_per_class=None):
    """
    Build long-tailed CIFAR loaders.

    Args:
        dataset: 'cifar10' or 'cifar100'
        batch_size: Batch size for every loader
        imbalance_ratio: n_max / n_min; 1 or less leaves the dataset balanced
        num_workers: DataLoader worker processes
        data_dir: Download/cache location
        image_size: None uses the resolution the CSL baseline used for this dataset
        seed: Controls which images each class keeps, so runs are reproducible
        val_per_class: Balanced validation images per class, drawn from the CIFAR training
            images left out of the LT subset; None takes the dataset default (50 / 20)

    Returns:
        dict with train_loader, train_eval_loader, val_loader, test_loader,
        samples_per_class, class_names, selected_indices, val_indices, num_classes and
        image_size
    """
    name = _normalize_name(dataset)
    spec = DATASET_SPECS[name]
    dataset_cls = spec['cls']
    num_classes = spec['num_classes']
    if image_size is None:
        image_size = spec['image_size']

    transform_train, transform_eval = build_transforms(name, image_size)

    train_set = dataset_cls(root=data_dir, train=True, download=True,
                            transform=transform_train)
    # Same underlying images, deterministic transform. Used for feature extraction and
    # exemplar selection, where augmentation noise would corrupt the comparison.
    train_set_eval = dataset_cls(root=data_dir, train=True, download=True,
                                 transform=transform_eval)
    test_set = dataset_cls(root=data_dir, train=False, download=True,
                           transform=transform_eval)

    selected_indices, samples_per_class = make_imbalanced_indices(
        train_set.targets, num_classes, imbalance_ratio, seed=seed
    )
    if val_per_class is None:
        val_per_class = spec['val_per_class']
    val_indices, removed = make_validation_indices(
        train_set.targets, num_classes, selected_indices, int(val_per_class), seed=seed
    )
    if removed:
        removed_set = set(removed)
        selected_indices = [i for i in selected_indices if i not in removed_set]
        targets = np.asarray(train_set.targets)
        for i in removed:
            samples_per_class[int(targets[i])] -= 1
        moved = sorted({int(targets[i]) for i in removed})
        print(f"  Validation: {len(removed)} image(s) of class(es) {moved} came out of the LT "
              f"training set (those classes keep all their CIFAR images); now "
              f"{[samples_per_class[c] for c in moved]} training images")

    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': torch.cuda.is_available(),
    }

    train_loader = DataLoader(Subset(train_set, selected_indices), shuffle=True,
                              **loader_kwargs)
    train_eval_loader = DataLoader(Subset(train_set_eval, selected_indices), shuffle=False,
                                   **loader_kwargs)
    # Validation images come from the training split, so they use the deterministic view.
    val_loader = DataLoader(Subset(train_set_eval, val_indices), shuffle=False,
                            **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)

    return {
        'train_loader': train_loader,
        'train_eval_loader': train_eval_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'samples_per_class': samples_per_class,
        'class_names': list(train_set.classes),
        'selected_indices': selected_indices,
        'val_indices': val_indices,
        'num_classes': num_classes,
        'image_size': image_size,
    }
