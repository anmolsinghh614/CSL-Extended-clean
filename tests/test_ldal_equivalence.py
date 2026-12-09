"""utils.ldal_loss.LDALLossFunc must reproduce the authors' CustomLossWithLDAL."""
import importlib.util
import os

import torch

from tests.conftest import REPO_ROOT
from utils.ldal_loss import LDALLossFunc


def _load_author_loss():
    # Imported by file path: references/ is not a package and must stay untouched.
    path = os.path.join(REPO_ROOT, 'references', 'author_reference', 'author_ldal_loss.py')
    spec = importlib.util.spec_from_file_location('author_ldal_loss', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CustomLossWithLDAL


def test_ldal_matches_author_over_three_epochs():
    torch.manual_seed(0)
    num_classes, batch, batches_per_epoch, alpha = 10, 32, 4, 1.0
    targets = list(range(num_classes))  # all-class targets, as the pipeline uses
    ours = LDALLossFunc(target_minority_classes=targets, num_classes=num_classes, alpha=alpha)
    theirs = _load_author_loss()(targets, num_classes, mode='full', alpha=alpha)

    for epoch in range(3):
        for _ in range(batches_per_epoch):
            # Skewed logits so prediction counts move between epochs and r_i is exercised.
            logits = torch.randn(batch, num_classes) * 3 + torch.linspace(0, 2, num_classes)
            labels = torch.randint(0, num_classes, (batch,))

            a = logits.clone().requires_grad_(True)
            b = logits.clone().requires_grad_(True)
            loss_ours = ours(labels, a, epoch)
            loss_theirs = theirs(labels, b, epoch)
            loss_ours.backward()
            loss_theirs.backward()

            assert torch.allclose(loss_ours, loss_theirs, atol=1e-5), \
                (epoch, float(loss_ours), float(loss_theirs))
            assert torch.allclose(a.grad, b.grad, atol=1e-5), epoch
