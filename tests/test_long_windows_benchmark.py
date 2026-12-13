import io
import json

import numpy as np
import pytest
import soundfile as sf

from scripts import benchmark_long_windows as bench


def test_cache_hashes_and_resampling(tmp_path, monkeypatch):
    raw = io.BytesIO()
    sf.write(raw, np.ones(8000, np.float32) * 0.1, 8000, format="WAV")
    audio = raw.getvalue()
    ref = "проверка"
    f = tmp_path / "fixture.json"
    f.write_text(
        json.dumps([{"id": 0, "sha256": bench.sha(audio), "reference_sha256": bench.sha(ref.encode())}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(bench, "FIXTURE", f)
    cache = tmp_path / "cache"
    with pytest.raises(FileNotFoundError, match="--download"):
        list(bench.load_clips(cache))
    calls = []

    def download(url, limit):
        calls.append(url)
        if "offset=0" in url:
            return json.dumps(
                {
                    "num_rows_total": 1,
                    "rows": [
                        {"row_idx": 0, "row": {"transcription": ref, "audio": [{"src": "https://example.test/a.wav"}]}}
                    ],
                }
            ).encode()
        return audio

    monkeypatch.setattr(bench, "read_url", download)
    row = list(bench.load_clips(cache, download=True))[0]
    assert row[:2] == (0, ref)
    assert row[2].shape == (16000,)
    assert len(calls) == 2
    np.testing.assert_array_equal(list(bench.load_clips(cache))[0][2], row[2])
    (cache / "00.wav").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cached fixture changed"):
        list(bench.load_clips(cache))


def test_noise_repeatable_and_bounded():
    x = np.linspace(-0.9, 0.9, 16000, dtype=np.float32)
    y = bench.add_noise(x, 123, -6)
    np.testing.assert_array_equal(y, bench.add_noise(x, 123, -6))
    assert y.dtype == np.float32
    assert np.max(abs(y)) <= 0.950001
    assert not np.array_equal(x, y)
