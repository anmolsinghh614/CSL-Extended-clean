"""Anchor set, head flip rate, balanced softmax and the acceptance gate."""
import types

import pytest
import torch
import torch.nn.functional as F

from orchestrator import MemoryConditionedOrchestrator as Orch


def _fake_self(tmp_path, num_classes=3, loss='balanced_softmax'):
    return types.SimpleNamespace(
        device=torch.device('cpu'),
        config={'paths': {'checkpoint_dir': str(tmp_path)},
                'model': {'num_classes': num_classes},
                'training': {'synthetic_loss': loss}},
        head_classes=[0], medium_classes=[1], tail_classes=[2])


def _hand_classifier():
    # Identity classifier over 3-d features: prediction = argmax of the feature itself.
    clf = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        clf.weight.copy_(torch.eye(3))
    return clf


def test_anchor_set_keeps_exactly_m1_correct_samples(tmp_path):
    clf = _hand_classifier()
    x = torch.tensor([[5., 0, 0], [0, 5., 0], [5., 0, 0], [0, 0, 5.], [0, 5., 0]])
    y = torch.tensor([0, 1, 1, 2, 0])  # samples 2 and 4 are wrong under M1
    fake = _fake_self(tmp_path)

    anchor = Orch._build_anchor_set(fake, clf, x, y, 'head_and_correct_tail', round_idx=1)
    assert anchor['mask'].tolist() == [True, True, False, True, False]
    saved = torch.load(tmp_path / 'anchor_set_round1.pt', weights_only=False)
    assert saved['indices'].tolist() == [0, 1, 3]

    head_only = Orch._build_anchor_set(fake, clf, x, y, 'head', round_idx=1, tag='_csl')
    assert head_only['mask'].tolist() == [True, False, False, False, False]
    assert (tmp_path / 'anchor_set_round1_csl.pt').exists()


def test_head_flip_rate_on_hand_built_example():
    # Reference model correct on 4 head val samples (positions 0-3); position 4 is not head.
    ref_head_correct = torch.tensor([True, True, True, True, False])
    labels = torch.tensor([0, 0, 0, 0, 2])
    preds = torch.tensor([0, 1, 0, 0, 1])  # one head sample flipped; position 4 ignored
    rate, count = Orch._head_flip_stats(ref_head_correct, torch.stack([preds, labels]))
    assert count == 1 and rate == pytest.approx(0.25)

    rate, count = Orch._head_flip_stats(torch.zeros(5, dtype=torch.bool),
                                        torch.stack([preds, labels]))
    assert (rate, count) == (0.0, 0)


def test_anchor_loss_zero_when_student_matches_teacher(tmp_path):
    clf = _hand_classifier()
    x = torch.tensor([[5., 0, 0], [0, 5., 0]])
    y = torch.tensor([0, 1])
    fake = _fake_self(tmp_path)
    anchor = Orch._build_anchor_set(fake, clf, x, y, 'head_and_correct_tail', round_idx=0)
    outputs = clf(x)
    loss = Orch._anchor_loss(fake, anchor, torch.tensor([0, 1]), outputs,
                             T=2.0, kl_lambda=1.0, margin_lambda=1.0, margin_m=0.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    # Synthetic samples (index -1) are never anchors.
    assert Orch._anchor_loss(fake, anchor, torch.tensor([-1, -1]), outputs,
                             T=2.0, kl_lambda=1.0, margin_lambda=1.0, margin_m=0.0) is None


def test_balanced_softmax_equals_ce_under_uniform_counts(tmp_path):
    fake = _fake_self(tmp_path, num_classes=5)
    criterion = Orch._build_synthetic_criterion(fake, torch.full((5,), 37.0))
    torch.manual_seed(0)
    logits, labels = torch.randn(16, 5), torch.randint(0, 5, (16,))
    assert torch.allclose(criterion(labels, logits), F.cross_entropy(logits, labels), atol=1e-6)

    # Non-uniform counts must differ from CE.
    skewed = Orch._build_synthetic_criterion(fake, torch.tensor([100., 50., 10., 5., 1.]))
    assert not torch.allclose(skewed(labels, logits), F.cross_entropy(logits, labels))


GATE_REF = dict(best_val_acc=50.0, ref_tail_acc=30.0, ref_head_acc=80.0, max_flip=0.03)


@pytest.mark.parametrize('val, tail, head, flip, accepted, reason', [
    (51.0, 31.0, 80.0, 0.00, True, 'accepted'),
    (51.0, 30.0, 80.5, 0.03, True, 'accepted'),            # ties on tail and flip limit pass
    (50.0, 31.0, 81.0, 0.00, False, 'val overall did not improve'),
    (52.0, 29.9, 81.0, 0.00, False, 'tail below reference'),
    (52.0, 31.0, 79.9, 0.00, False, 'head accuracy below reference'),  # head drop
    (52.0, 31.0, 81.0, 0.031, False, 'head flip rate too high'),       # flip limit
])
def test_gate_decision(val, tail, head, flip, accepted, reason):
    assert Orch._gate_decision(val, tail, head, flip, **GATE_REF) == (accepted, reason)
