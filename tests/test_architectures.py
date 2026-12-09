"""Every selectable backbone runs forward with return_features on a 2-image batch."""
import pytest
import torch

from models import ARCH_CHOICES, feature_dim_for
import models

CIFAR_STYLE = {'ResNet32', 'ResNet56', 'ResNet110'}


@pytest.mark.parametrize('arch', ARCH_CHOICES)
def test_forward_return_features(arch):
    image_size = 32 if arch in CIFAR_STYLE else 64
    model = getattr(models, arch)(num_classes=7, pretrained=False, image_size=image_size).eval()
    with torch.no_grad():
        logits, features = model(torch.randn(2, 3, image_size, image_size),
                                 return_features=True)
    assert logits.shape == (2, 7)
    assert features.shape == (2, feature_dim_for(arch))
