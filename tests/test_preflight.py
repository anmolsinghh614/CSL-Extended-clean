"""Generation models are loaded before base training, without disturbing the RNG stream."""
import random

import numpy as np
import torch

from orchestrator import MemoryConditionedOrchestrator as Orch
from pipeline_config import get_default_config


def test_rng_state_roundtrip():
    random.seed(3), np.random.seed(3), torch.manual_seed(3)
    state = Orch._capture_rng_state()
    first = (random.random(), np.random.rand(), torch.rand(1).item())

    # Something (e.g. model weight init while loading CLIP/BLIP) consumes the generators...
    random.random(), np.random.rand(5), torch.rand(7)
    Orch._restore_rng_state(state)

    # ...and the next draws are exactly what they would have been.
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == first


class _Stub(Orch):
    """The pipeline's control flow with every heavy step replaced by a recorder."""

    def __init__(self):
        self.calls = []
        self.config = get_default_config()
        self.metrics = {'generation_rounds': [], 'round_summaries': []}

    def step1_create_imbalanced_dataset(self): self.calls.append('step1')
    def _preflight_generation_models(self): self.calls.append('preflight')
    def step2_train_memory_bank(self, epochs=20): self.calls.append('step2')
    def step3_generate_prompts(self, target_classes=None): self.calls.append('step3')
    def step4_generate_images(self, prompts): self.calls.append('step4')
    def step5_extract_features(self, images=None, target_classes=None): self.calls.append('step5')
    def step6_train_with_synthetic(self, features, epochs=5):
        self.calls.append('step6')
        return {'overall': 5.0, 'tail': 5.0}
    def _select_logit_adjustment(self): self.calls.append('la')
    def _generate_final_report(self): self.calls.append('report')


def test_preflight_runs_before_base_training_when_generation_is_planned():
    stub = _Stub()
    stub.tail_classes = [1]
    stub.run_iterative_improvement(max_rounds=1)
    assert stub.calls[:3] == ['step1', 'preflight', 'step2']


def test_baseline_only_never_loads_generation_models():
    stub = _Stub()
    stub.run_iterative_improvement(max_rounds=3, baseline_only=True)
    assert 'preflight' not in stub.calls
    assert stub.calls == ['step1', 'step2', 'la', 'report']
