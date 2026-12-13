# Experimental energy recovery (PyTorch GigaAM v4 RNNT)

Opt in with ASR_EXPERIMENTAL_ENERGY_RECOVERY=1 before starting the application. This affects the shared PyTorch backend only for v4_rnnt; defaults and other models/backends are unchanged. The option takes precedence over ASR_SEGMENTATION_MODE for that model. For files longer than 35 seconds it preserves the configured original segmentation strategy without loading an additional detector. This is a temporary experiment scope, not a recommended universal duration threshold.

The mode reuses ONNX Pyannote segmentation on CPU, existing model cache, native overlap planner and word assembly. It expands omitted energetic regions and applies bounded local gain before decoding, retaining the native long-active-gap fallback. Energy alone is not speech probability. On absent or failed VAD it falls back to full coverage. No new mandatory runtime dependencies. The optional existing ONNX model must be available or downloadable in the normal cache. The existing offline configuration is respected.

## Preliminary reproducible evaluation

Golos Farfield (bond005/sberdevices_golos_100h_farfield, default/test), seed 31415, 24 source utterances, 6 short groups in each condition; original and artificially noisy stereo mixed to mono and written to PCM16. Noise 0/-6 dB in two of four clips. Same samples reused for long continuous synthetic streams, not natural dialogue. Micro WER/CER, lowercase, ё→е, punctuation ignored. Baseline overlap_chunks. RTX 3070 CUDA, ONNX detector CPU. The evaluation is a replay of a previously examined sample, not a fresh held-out result.

| Condition | Baseline WER | Experimental WER | Baseline CER | Experimental CER |
|---|---:|---:|---:|---:|
| original short | 6.93% (7/101) | 5.94% (6/101) | 4.65% (27/581) | 3.27% (19/581) |
| original long | 8.91% (9/101) | 8.91% (9/101) | 6.54% (38/581) | 6.54% (38/581) |
| noisy short | 23.76% (24/101) | 13.86% (14/101) | 22.38% (130/581) | 10.33% (60/581) |
| noisy long | 26.73% (27/101) | 26.73% (27/101) | 23.58% (137/581) | 23.58% (137/581) |

17 paired acoustic cases completed, including 3 non-speech signals (zero words in both modes). Both long inputs produced exactly identical texts between enabled and disabled. At least one clean short group regressed; aggregate improvements are preliminary. No general long-form, speaker-attribution or noisy non-speech accuracy claim. The portable benchmark reproduced all 34 original/experimental texts and metrics.

101 targeted ASR tests and 3 benchmark tests passed on the integration overlay; one pre-existing Windows path-separator test failed on the original backend and was excluded in the targeted rerun. Full upstream CI, front-end smoke tests, packaging and local deploy remain pending.

## Reproduce

From the repository root, using the existing application Python environment:

    python -m scripts.benchmark_energy_recovery --cache /path/to/public-cache --output /path/to/results.json --download

The fixture manifest contains public Golos Farfield dataset row IDs and SHA-256 of both audio and references. No personal data or audio is shipped. The download flag explicitly permits downloading missing public fixtures; omit it for an already populated cache. Dataset revisions or encoding changes causing hash mismatches are rejected. The usual model cache and offline settings apply. This pilot is not a general ASR release gate and does not qualify long-form quality improvement.
