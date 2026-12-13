#!/usr/bin/env python3
"""Paired, reproducible public-audio pilot for experimental energy recovery."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.benchmark_asr_backends import _edit_distance, normalize_text

DATASET = "bond005/sberdevices_golos_100h_farfield"
SEED = 31415
RATE = 16000
FIXTURE = Path(__file__).with_name("energy_recovery_fixture.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_url(url: str, limit: int) -> bytes:
    if urllib.parse.urlparse(url).scheme != "https":
        raise ValueError("expected HTTPS")
    with urllib.request.urlopen(url, timeout=30) as response:
        if urllib.parse.urlparse(response.geturl()).scheme != "https":
            raise ValueError("insecure redirect")
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError("download exceeds size limit")
    return content


def load_clips(cache: Path, *, download: bool = False):
    """Reuse an existing public corpus cache; verify every audio/reference hash."""
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cache.mkdir(parents=True, exist_ok=True)
    metadata = cache / "manifest.json"
    old = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {"rows": []}
    by_id = {r["id"]: r for r in old["rows"]}
    clips = []
    changed = False
    for row in expected:
        i = row["id"]
        path = cache / f"{i:04}.wav"
        ref = by_id.get(i, {}).get("reference")
        if not path.exists() or ref is None:
            if not download:
                raise FileNotFoundError(f"Missing fixture {i}; use --download to populate the public cache")
            url = "https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode(
                {"dataset": DATASET, "config": "default", "split": "test", "offset": i, "length": 1}
            )
            item = json.loads(read_url(url, 1000000))["rows"][0]
            if item["row_idx"] != i:
                raise ValueError("dataset row mismatch")
            ref = item["row"]["transcription"]
            audio = read_url(item["row"]["audio"][0]["src"], 4000000)
            if sha(audio) != row["sha256"] or sha(ref.encode("utf-8")) != row["reference_sha256"]:
                raise ValueError(f"public fixture changed: {i}")
            path.write_bytes(audio)
            by_id[i] = {"id": i, "reference": ref, "sha256": row["sha256"], "file": path.name}
            changed = True
        audio = path.read_bytes()
        if sha(audio) != row["sha256"] or sha(ref.encode("utf-8")) != row["reference_sha256"]:
            raise ValueError(f"cached fixture changed: {i}")
        x, rate = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        if rate != RATE or not 0 < len(x) <= RATE * 30:
            raise ValueError("unexpected audio format")
        clips.append((ref, x.mean(1)))
    if changed or not metadata.exists():
        # Preserve unrelated fields and rows in an existing shared manifest.
        old.setdefault("dataset", DATASET)
        old.setdefault("seed", SEED)
        old["rows"] = list(by_id.values())
        tmp = metadata.with_suffix(".tmp")
        tmp.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(metadata)
    return clips


def short_fixture(clips, group: int, noisy: bool) -> np.ndarray:
    pieces = []
    for j, (_, x) in enumerate(clips[group * 4 : group * 4 + 4]):
        pieces.append(np.zeros((48000, 2), np.float32))
        gains = (1.0, 1.0) if not noisy or j in (0, 3) else ((0.035, 0.07) if j == 1 else (0.10, 0.03))
        a = np.stack([x * gains[0], x * gains[1]], 1).astype(np.float32)
        if noisy and j in (1, 2):
            z = np.random.default_rng(SEED * 1000 + group * 10 + j).standard_normal(a.shape).astype(np.float32)
            a += (
                z
                * np.sqrt(np.mean(a * a, axis=0))
                / np.maximum(np.sqrt(np.mean(z * z, axis=0)), 1e-8)
                * 10 ** (-(0 if j == 1 else -6) / 20)
            )
        pieces.append(a)
    pieces.append(np.zeros((48000, 2), np.float32))
    return np.concatenate(pieces).mean(1)


def long_fixture(clips, noisy: bool) -> np.ndarray:
    pieces = [np.zeros(RATE, np.float32)]
    for i, (_, x) in enumerate(clips):
        if noisy and i % 4 in (1, 2):
            x = x * 0.07
            z = np.random.default_rng(314150000 + i).standard_normal(len(x)).astype(np.float32)
            x = x + z * np.sqrt(np.mean(x * x)) / max(np.sqrt(np.mean(z * z)), 1e-8) * 10 ** (
                -(0 if i % 4 == 1 else -6) / 20
            )
        pieces.extend([x, np.zeros(int(RATE * (0.12, 0.4, 0.8)[i % 3]), np.float32)])
    return np.concatenate([*pieces, np.zeros(RATE, np.float32)])


def metrics(reference, hypothesis):
    a, b = normalize_text(reference).split(), normalize_text(hypothesis).split()
    ac, bc = list("".join(a)), list("".join(b))
    return {"errors": _edit_distance(a, b), "ref": len(a), "cer_errors": _edit_distance(ac, bc), "chars": len(ac)}


def run(cache: Path, output: Path, *, download=False):
    from src.core.asr.pytorch_backend import PyTorchBackend

    clips = load_clips(cache, download=download)
    backend = PyTorchBackend(revision="v4_rnnt", segmentation_mode="overlap_chunks", energy_recovery=False)
    backend.long_overlap_windows = False  # Isolate the energy-recovery experiment from ambient settings.
    if not backend.load(logger=print):
        raise RuntimeError("GigaAM v4 model could not load")
    device = backend.device
    results = []
    try:
        cases = []
        for condition in ("original", "noisy"):
            for g in range(6):
                cases.append(
                    (
                        condition,
                        g,
                        short_fixture(clips, g, condition == "noisy"),
                        " ".join(ref for ref, _ in clips[g * 4 : g * 4 + 4]),
                    )
                )
            cases.append(
                (condition, None, long_fixture(clips, condition == "noisy"), " ".join(ref for ref, _ in clips))
            )
        cases.extend(
            [
                ("silence", None, np.zeros(RATE * 12, np.float32), ""),
                ("white_noise", None, np.random.default_rng(42).normal(0, 0.01, RATE * 12).astype(np.float32), ""),
                ("hum", None, (0.01 * np.sin(np.arange(RATE * 12) * 2 * np.pi * 100 / RATE)).astype(np.float32), ""),
            ]
        )
        with tempfile.TemporaryDirectory(prefix="energy-recovery-bench-") as tmp:
            wav = Path(tmp) / "fixture.wav"
            for condition, group, audio, ref in cases:
                sf.write(wav, audio, RATE, subtype="PCM_16")
                row = {"condition": condition, "group": group, "duration": len(audio) / RATE, "variants": {}}
                for enabled in (False, True):
                    backend.energy_recovery = enabled
                    start = time.perf_counter()
                    segments = backend.transcribe_longform(str(wav))
                    elapsed = time.perf_counter() - start
                    text = " ".join(s["transcription"] for s in segments)
                    row["variants"][str(enabled)] = {
                        "text": text,
                        "metrics": metrics(ref, text),
                        "seconds": elapsed,
                        "mode": backend.segmentation_mode,
                        "reason": backend.segmentation_fallback_reason,
                    }
                if len(audio) / RATE > 35 and row["variants"]["False"]["text"] != row["variants"]["True"]["text"]:
                    raise AssertionError("long-file fallback changed the baseline text")
                results.append(row)
                print(condition, group, [v["metrics"]["errors"] for v in row["variants"].values()], flush=True)
    finally:
        backend.unload()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"dataset": DATASET, "seed": SEED, "device": device, "rows": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download only missing public fixtures")
    args = parser.parse_args()
    run(args.cache, args.output, download=args.download)


if __name__ == "__main__":
    main()
