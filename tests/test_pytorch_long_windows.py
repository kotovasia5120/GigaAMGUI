from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from src.core.asr.pytorch_backend import PyTorchBackend


@pytest.mark.parametrize(
    ("revision", "strategy", "enabled", "expected_max"),
    [
        ("v4_rnnt", "overlap_chunks", "0", 20),
        ("v4_rnnt", "overlap_chunks", "1", 30),
        ("v4_rnnt", "overlap_chunks", "invalid", 20),
        ("v3_e2e_rnnt", "overlap_chunks", "1", 20),
        ("v4_rnnt", "fixed_chunks", "1", 20),
    ],
)
def test_experimental_window_scope(tmp_path, monkeypatch, revision, strategy, enabled, expected_max):
    monkeypatch.setenv("ASR_EXPERIMENTAL_LONG_WINDOWS", enabled)
    backend = PyTorchBackend(revision=revision, segmentation_mode=strategy)
    calls = []

    def forward(wav, length):
        calls.append(wav.shape[-1])
        return wav, length

    backend.model = SimpleNamespace(_device="cpu", _dtype=torch.float32, forward=forward)
    backend.device = "cpu"
    backend._decode_chunk = lambda *args: ("hello", None)
    p = tmp_path / "long.wav"
    sf.write(p, np.full(16000 * 61, 0.01, np.float32), 16000, subtype="FLOAT")
    progress = []
    backend.transcribe_longform(str(p), progress_callback=lambda a, b, c: progress.append(a))
    assert max(calls) <= expected_max * 16000
    if expected_max == 30:
        assert max(calls) > 20 * 16000
        assert len(calls) == 3
    assert progress[-1] == 1
    assert progress == sorted(progress)
    assert backend.segmentation_mode == strategy
