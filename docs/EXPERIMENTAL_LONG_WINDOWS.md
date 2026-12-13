# Experimental 30-second overlap windows

Set ASR_EXPERIMENTAL_LONG_WINDOWS=1 and ASR_SEGMENTATION_MODE=overlap_chunks
for PyTorch GigaAM v4 RNNT. The default remains 20 s, with 2 s overlap.
Native VAD and fixed chunks are unchanged; other model revisions are unchanged.
When both options are enabled, energy recovery takes precedence on files up to 35 seconds. Longer files use the selected native strategy, including the optional 30-second overlap windows.
The 30 s mode reduces the number of decode calls; results depend on the audio.

Preliminary local pilot: 20 Podlodka Speech test excerpts, WER 5.58 to 5.49%,
CER 3.35 to 2.54%. With added stationary noise, 0 dB WER 17.94 to 17.17%,
-6 dB WER 44.03 to 42.40%. Two LibriVox multi-reader dialogue clips with
partly ASR-refined references: WER 24.75 to 21.91% at 0 dB and 58.01 to
57.81% at -6 dB. These are exploratory tests, not evidence that every
long noisy conversation improves. No speaker attribution changes.

## Reproduce the noisy Podlodka pilot

    python -m scripts.benchmark_long_windows --cache /path/to/podlodka-cache --output /path/to/results.json --download

Twenty public test clips, deterministic white noise at 0 and -6 dB, FLOAT WAV input, paired native overlap decoding. Hashes of both audio and references are verified; no audio or private transcripts are distributed. Omit --download to use the existing cache. This is a replay of the previously examined sample, not a held-out test.
