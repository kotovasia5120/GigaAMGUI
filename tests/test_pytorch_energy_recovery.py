from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from src.core.asr.pytorch_backend import PyTorchBackend
from src.utils.cancellation import ProcessingCancelled


def fake_backend(enabled=True, revision="v4_rnnt"):
    b = PyTorchBackend(revision=revision, segmentation_mode="overlap_chunks", energy_recovery=enabled)
    calls = []

    def forward(wav, length):
        calls.append(wav.detach().cpu().numpy().copy())
        return wav, length

    b.model = SimpleNamespace(_device="cpu", _dtype=torch.float32, forward=forward)
    b.device = "cpu"
    b._decode_chunk = lambda *args: ("hello", None)
    return b, calls


class Detector:
    def __init__(self, regions):
        self.regions = regions
        self.calls = 0
        self.unloaded = False

    def infer(self, x):
        self.calls += 1
        p = np.zeros((1, int(len(x) / 1600), 3), np.float32)
        for a, b in self.regions:
            p[0, int(a * 10) : int(b * 10), 0] = 0.9
        return SimpleNamespace(probabilities=p, window_starts=np.array([0.0]), frame_step=0.1)

    def unload(self):
        self.unloaded = True


def test_energy_native_path_no_reentrant_lock(tmp_path):
    b, calls = fake_backend()
    d = Detector([(1, 2)])
    b._energy_detector = d
    x = np.zeros(16000 * 6, np.float32)
    x[16000:32000] = 0.2
    x[64000:80000] = 0.01
    p = tmp_path / "test.wav"
    sf.write(p, x, 16000, subtype="FLOAT")
    progress = []
    result = b.transcribe_longform(str(p), progress_callback=lambda a, b, c: progress.append(a))
    assert b.segmentation_mode == "energy_recovery"
    assert len(result) == len(calls) == 2
    assert progress[-1] == 1 and progress == sorted(progress)
    assert d.calls == 1
    assert np.max(calls[1]) > 0.01
    b.unload()
    assert d.unloaded and b._energy_detector is None


def test_long_file_no_detection_and_baseline(tmp_path):
    p = tmp_path / "long.wav"
    sf.write(p, np.full(16000 * 36, 0.01, np.float32), 16000, subtype="FLOAT")
    b, calls = fake_backend()
    d = Detector([])
    b._energy_detector = d
    result = b.transcribe_longform(str(p))
    original, original_calls = fake_backend(False)
    assert result == original.transcribe_longform(str(p))
    assert d.calls == 0
    assert b.segmentation_mode == "overlap_chunks"
    assert b.segmentation_fallback_reason == original.segmentation_fallback_reason
    assert all(np.array_equal(a, z) for a, z in zip(calls, original_calls, strict=True))


def test_opt_in_and_model_scope(monkeypatch):
    monkeypatch.delenv("ASR_EXPERIMENTAL_ENERGY_RECOVERY", raising=False)
    assert not PyTorchBackend(revision="v4_rnnt").energy_recovery
    monkeypatch.setenv("ASR_EXPERIMENTAL_ENERGY_RECOVERY", "1")
    assert PyTorchBackend(revision="v4_rnnt").energy_recovery
    assert not PyTorchBackend(revision="v4_rnnt", energy_recovery=False).energy_recovery
    assert not PyTorchBackend(revision="v3_e2e_rnnt", energy_recovery=True).energy_recovery


def test_no_speech_and_failure(tmp_path):
    p = tmp_path / "test.wav"
    sf.write(p, np.zeros(16000, np.float32), 16000)
    b, calls = fake_backend()
    d = Detector([])
    b._energy_detector = d
    assert b.transcribe_longform(str(p)) == []
    assert d.calls == 0 and not calls
    sf.write(p, np.ones(16000, np.float32) * 0.01, 16000)
    assert b.transcribe_longform(str(p))
    assert d.calls == 1 and b.segmentation_mode == "overlap_chunks"


def test_cancel_before_detector(tmp_path):
    p = tmp_path / "test.wav"
    sf.write(p, np.full(16000, 0.01, np.float32), 16000)
    b, calls = fake_backend()
    d = Detector([])
    b._energy_detector = d
    with pytest.raises(ProcessingCancelled):
        b.transcribe_longform(str(p), cancel_check=lambda: True)
    assert d.calls == 0 and not calls


@pytest.mark.parametrize("strategy", ["fixed_chunks", "vad"])
def test_long_file_preserves_configured_strategy(tmp_path, strategy):
    p = tmp_path / "long.wav"
    sf.write(p, np.full(16000 * 36, 0.01, np.float32), 16000, subtype="FLOAT")
    b, calls = fake_backend()
    original, original_calls = fake_backend(False)
    for backend in (b, original):
        backend.segmentation_strategy = strategy
        backend._vad_cache.segment = lambda *a, **k: [(0.0, 36.0)]
    d = Detector([])
    b._energy_detector = d
    assert b.transcribe_longform(str(p)) == original.transcribe_longform(str(p))
    assert b.segmentation_mode == original.segmentation_mode
    assert b.segmentation_fallback_reason == original.segmentation_fallback_reason
    assert d.calls == 0
    assert all(np.array_equal(a, z) for a, z in zip(calls, original_calls, strict=True))

@pytest.mark.parametrize("duration, expected_mode", [(30, "energy_recovery"), (36, "overlap_chunks")])
def test_both_experiments(tmp_path, monkeypatch, duration, expected_mode):
    monkeypatch.setenv("ASR_EXPERIMENTAL_LONG_WINDOWS", "1")
    b, calls = fake_backend()
    d = Detector([(0, duration)])
    b._energy_detector = d
    p = tmp_path / "combined.wav"
    sf.write(p, np.full(16000 * duration, .02, np.float32), 16000, subtype="FLOAT")
    b.transcribe_longform(str(p))
    assert b.segmentation_mode == expected_mode
    if duration <= 35:
        assert d.calls == 1
        assert max(x.shape[-1] for x in calls) <= 12 * 16000
    else:
        assert d.calls == 0
        assert max(x.shape[-1] for x in calls) <= 30 * 16000
