"""The settings that keep the models within the memory of an 8 GB Mac."""
import os

import detector


def test_small_memory_blocks_are_asked_for():
    assert float(os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]) < 1


def test_half_precision_only_on_the_graphics_chip(monkeypatch):
    import torch
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert detector._half_precision() == {}
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert detector._half_precision() == {"dtype": torch.float16}
