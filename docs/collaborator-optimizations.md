# Collaborator implementation and comparative profiling

[Adit Kothari's public Apache-2.0 repository](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter) is a separate implementation derived from Google Coral's keyword spotter. We inspected the source, license and four CSV runs. The local custom command-control version is preserved separately; the two versions are not merged or claimed to be identical.

## Changes in the collaborator version

- Stateful 31-tap windowed-sinc FIR filtering before 48-to-16 kHz decimation, preserving history and sampling phase between chunks to reduce aliasing.
- Per-stage time measurement, per-inference CSV logging, optional runtime duration, backend selection, and warm-up tracking.
- Guard against false triggers caused by negative indexing when no phrase crosses the threshold; the local version also contains a nonnegative detection guard.
- Explicit interpreter/delegate cleanup at shutdown and a setup diagnostic.
- External timing wrapper for measuring the unchanged Google implementation.

Source: [model.py](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter/blob/main/model.py), [run_model.py](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter/blob/main/run_model.py), [time_original.py](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter/blob/main/tools/time_original.py), [README](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter). These are linked rather than duplicating and relabelling the collaborator's work. Source blob SHAs examined: `a5a2401448de7e2f7a7087c9569c0edff5d4f925` (model.py), `6bb72d2fc00c7dc1807c2280606dee1739fe862f` (run_model.py), `7667715aafa9e0d73b0d0634fb38696b3fc4a751` (time_original.py).

## Results

[Sanitized aggregate CSV](../benchmarks/collaborator_timing_summary.csv) calculated from the [raw public measurements](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter/tree/main/inference), excluding warm-up rows. All four runs used a laptop with Coral USB Accelerator and 16 kHz input. Modified versus original 60-second median invoke was 1.415 versus 1.458 ms; mean compute 3.286 versus 3.415 ms; mean microphone wait 325.88 versus 326.18 ms. Hence roughly 99% of each loop is audio wait. The FIR improvement addresses signal processing quality, not proven latency or speech recognition accuracy. The measured 16 kHz runs do not test the 48 kHz filtering path and were not interleaved. Small timing differences are not strong evidence of speedup. A separate reported mel-matrix caching experiment reduced one function's time from 399 to 125 microseconds; it is a reported future optimization, not an assertion that the local code implements it.
