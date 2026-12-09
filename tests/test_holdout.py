"""iNaturalist selection split: held out of train, never from few-shot classes, never empty."""
import pytest

from dataloaders import lt_image_loader
from dataloaders.lt_image_loader import holdout_from_train


def _toy_split():
    # class 0: 2 images (few-shot), class 1: 10, class 2: 25
    labels = [0] * 2 + [1] * 10 + [2] * 25
    paths = [f'img_{i}.jpg' for i in range(len(labels))]
    return paths, labels


def test_holdout_is_disjoint_one_per_eligible_class():
    paths, labels = _toy_split()
    tr_p, tr_l, va_p, va_l = holdout_from_train(paths, labels, per_class=1, min_train=10)

    assert set(tr_p).isdisjoint(va_p)
    assert len(tr_p) + len(va_p) == len(paths)
    assert sorted(va_l) == [1, 2]                      # class 0 (2 images) keeps everything
    assert tr_l.count(0) == 2 and tr_l.count(1) == 9 and tr_l.count(2) == 24
    # Pairing of paths and labels is preserved.
    index = {p: l for p, l in zip(paths, labels)}
    assert all(index[p] == l for p, l in zip(tr_p, tr_l))
    assert all(index[p] == l for p, l in zip(va_p, va_l))


def test_holdout_is_deterministic_per_seed():
    paths, labels = _toy_split()
    a = holdout_from_train(paths, labels, seed=7)
    b = holdout_from_train(paths, labels, seed=7)
    assert a == b


def test_loader_refuses_an_empty_selection_split(monkeypatch, tmp_path):
    # Every class is below min_train, so nothing can be held out.
    monkeypatch.setattr(lt_image_loader, 'read_split',
                        lambda _d, _s: ([f'c{i}/x.jpg' for i in range(8142)], list(range(8142))))
    with pytest.raises(ValueError, match='validation'):
        lt_image_loader.get_lt_image_loaders('inaturalist', num_workers=0, data_root=str(tmp_path))
