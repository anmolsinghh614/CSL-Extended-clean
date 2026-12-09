from .resnet import ResNet18, ResNet32, ResNet34, ResNet50, ResNet56, ResNet101, ResNet110
from .resnext import ResNeXt50, ResNeXt101


# Penultimate feature width of every backbone the pipeline can build. The memory-bank
# reservoir is sized from it before the model exists, so it is derived from the architecture
# rather than guessed.
ARCH_FEATURE_DIMS = {
    'ResNet32': 64, 'ResNet56': 64, 'ResNet110': 64,
    'ResNet18': 512, 'ResNet34': 512,
    'ResNet50': 2048, 'ResNet101': 2048, 'ResNeXt50': 2048,
}
ARCH_CHOICES = ['ResNet32', 'ResNet56', 'ResNet110', 'ResNet34', 'ResNet50', 'ResNet101',
                'ResNeXt50']


def feature_dim_for(arch):
    """Penultimate feature width of a backbone."""
    if arch not in ARCH_FEATURE_DIMS:
        raise ValueError(f"Unknown architecture {arch!r}; expected one of {sorted(ARCH_FEATURE_DIMS)}")
    return ARCH_FEATURE_DIMS[arch]
