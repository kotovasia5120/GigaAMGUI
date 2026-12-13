import io
import json

import numpy as np
import pytest
import soundfile as sf

from scripts import benchmark_energy_recovery as bench


def audio_bytes(value):
    out = io.BytesIO()
    sf.write(out, np.full(1600, value, np.float32), 16000, format="WAV", subtype="PCM_16")
    return out.getvalue()


def test_partial_manifest_merges_and_reuses_cache(tmp_path, monkeypatch):
    fixture = tmp_path / "fixture.json"
    cache = tmp_path / "cache"
    cache.mkdir()
    raw = [audio_bytes(0.1), audio_bytes(0.2)]
    refs = ["первый", "второй"]
    rows = [
        {"id": i, "sha256": bench.sha(x), "reference_sha256": bench.sha(refs[i].encode())} for i, x in enumerate(raw)
    ]
    fixture.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(bench, "FIXTURE", fixture)
    (cache / "0000.wav").write_bytes(raw[0])
    manifest = {
        "dataset": bench.DATASET,
        "keep": "metadata",
        "rows": [
            {"id": 0, "reference": refs[0], "sha256": rows[0]["sha256"], "extra": 7},
            {"id": 99, "reference": "unrelated"},
        ],
    }
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    urls = []

    def download(url, limit):
        urls.append(url)
        if "offset=1" in url:
            return json.dumps(
                {
                    "rows": [
                        {
                            "row_idx": 1,
                            "row": {"transcription": refs[1], "audio": [{"src": "https://example.test/1.wav"}]},
                        }
                    ]
                }
            ).encode()
        assert url == "https://example.test/1.wav"
        return raw[1]

    monkeypatch.setattr(bench, "read_url", download)
    assert [r for r, _ in bench.load_clips(cache, download=True)] == refs
    assert len(urls) == 2
    new = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    assert new["keep"] == "metadata"
    assert {r["id"] for r in new["rows"]} == {0, 1, 99}
    assert new["rows"][0]["extra"] == 7
    assert [r for r, _ in bench.load_clips(cache)] == refs
    assert len(urls) == 2
    (cache / "0001.wav").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cached fixture changed"):
        bench.load_clips(cache)


def test_fixture_missing_requires_explicit_download(tmp_path, monkeypatch):
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps([{"id": 1, "sha256": "x", "reference_sha256": "y"}]), encoding="utf-8")
    monkeypatch.setattr(bench, "FIXTURE", fixture)
    with pytest.raises(FileNotFoundError, match="--download"):
        bench.load_clips(tmp_path / "cache")


def test_no_speech_metric_counts_insertions():
    assert bench.metrics("", "лишнее слово") == {"errors": 2, "ref": 0, "cer_errors": 11, "chars": 0}
