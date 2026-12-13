"""Reproduce the 20/30-second GigaAM v4 window pilot on Podlodka Speech."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import time
import urllib.parse
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from scripts.benchmark_energy_recovery import metrics, read_url, sha

DATASET = "bond005/podlodka_speech"
FIXTURE = Path(__file__).with_name("long_windows_fixture.json")
RATE = 16000


def load_clips(cache: Path, *, download: bool = False):
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cache.mkdir(parents=True, exist_ok=True)
    metadata = cache / "manifest.json"
    old = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {"rows": []}
    by_id = {r["id"]: r for r in old["rows"]}
    changed = False
    for row in expected:
        i = row["id"]
        path = cache / f"{i:02}.wav"
        ref = by_id.get(i, {}).get("reference")
        if not path.exists() or ref is None:
            if not download:
                raise FileNotFoundError(f"Missing fixture {i}; use --download")
            url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
                {"dataset": DATASET, "config": "default", "split": "test", "offset": i, "length": 1}
            )
            data = json.loads(read_url(url, 1000000))
            item = data["rows"][0]
            if item["row_idx"] != i or data["num_rows_total"] != len(expected):
                raise ValueError("dataset row mismatch")
            ref = item["row"]["transcription"]
            audio = read_url(item["row"]["audio"][0]["src"], 8000000)
            if sha(audio) != row["sha256"] or sha(ref.encode("utf-8")) != row["reference_sha256"]:
                raise ValueError(f"public fixture changed: {i}")
            path.write_bytes(audio)
            by_id[i] = {**by_id.get(i, {}), "id": i, "reference": ref, "sha256": row["sha256"], "file": path.name}
            changed = True
        audio = path.read_bytes()
        if sha(audio) != row["sha256"] or sha(ref.encode("utf-8")) != row["reference_sha256"]:
            raise ValueError(f"cached fixture changed: {i}")
        x, rate = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        if not 0 < len(x) <= rate * 90:
            raise ValueError("unexpected fixture duration")
        x = x.mean(axis=1)
        if rate != RATE:
            g = gcd(rate, RATE)
            x = resample_poly(x, RATE // g, rate // g).astype(np.float32)
        yield i, ref, x
    if changed:
        old.setdefault("dataset", DATASET)
        old["rows"] = list(by_id.values())
        tmp = metadata.with_suffix(".tmp")
        tmp.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(metadata)


def add_noise(x, seed, snr):
    z = np.random.default_rng(seed).standard_normal(len(x)).astype(np.float32)
    y = x + z * np.sqrt(np.mean(x * x)) / max(np.sqrt(np.mean(z * z)), 1e-8) * 10 ** (-snr / 20)
    return (y * min(1.0, 0.95 / max(float(np.max(abs(y))), 1e-8))).astype(np.float32)


def run(cache: Path, output: Path, *, download=False):
    from src.core.asr.pytorch_backend import PyTorchBackend

    clips = list(load_clips(cache, download=download))
    b = PyTorchBackend(revision="v4_rnnt", segmentation_mode="overlap_chunks", energy_recovery=False)
    if not b.load(logger=print):
        raise RuntimeError("GigaAM v4 model could not load")
    device = b.device
    rows = []
    try:
        with tempfile.TemporaryDirectory(prefix="long-windows-bench-") as tmp:
            wav = Path(tmp) / "fixture.wav"
            for i, ref, audio in clips:
                for snr in (0, -6):
                    x = add_noise(audio, 314159 + i, snr)
                    sf.write(wav, x, RATE, subtype="FLOAT")
                    row = {"id": i, "snr": snr, "duration": len(x) / RATE, "variants": {}}
                    for enabled, key in ((False, "20/2"), (True, "30/2")):
                        b.long_overlap_windows = enabled
                        t = time.perf_counter()
                        segments = b.transcribe_longform(str(wav))
                        elapsed = time.perf_counter() - t
                        text = " ".join(s["transcription"] for s in segments)
                        row["variants"][key] = {
                            "text": text,
                            "metrics": metrics(ref, text),
                            "seconds": elapsed,
                            "mode": b.segmentation_mode,
                        }
                    rows.append(row)
                    print(i, snr, [v["metrics"]["errors"] for v in row["variants"].values()], flush=True)
    finally:
        b.unload()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"dataset": DATASET, "device": device, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.output, download=args.download)


if __name__ == "__main__":
    main()
