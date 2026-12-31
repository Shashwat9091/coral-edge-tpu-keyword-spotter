# Coral Edge TPU Keyword Spotter & Voice Control

An Edge AI research project using the Google Coral USB Accelerator to recognize spoken phrases locally and demonstrate Windows keyboard/application control, with companion Raspberry Pi 5 synthetic model invocation and comparative latency analysis. This repository is the audio component of the [Coral vision and MobileViTv2 study](https://github.com/Shashwat9091/coral-edge-tpu-computer-vision).

## Architecture

```mermaid
flowchart LR
 A[Audio capture] --> B[Host CPU buffer and resampling]
 B --> C[Log-mel feature extraction]
 C --> D[198 x 32 uint8 tensor]
 D --> E[Coral Edge TPU inference]
 E --> F[Host score and threshold logic]
 F --> G[Accepted command and event logging]
```

## Implementations

- **Original:** [Google Coral keyword spotter](https://github.com/google-coral/project-keyword-spotter) provides the model interface, audio capture and log-mel preprocessing.
- **This project:** `model.py`, `run_custom_voice_control.py` and `config/commands_custom_windows.txt` preserve the local custom command-control version, confidence and CSV logging. The custom runner interacts with the active local application; be cautious about focus and use only with consent. No audio recordings are published.
- **Collaborator version:** [Adit Kothari's optimized and instrumented implementation](https://github.com/Adit-Kothari/edge-tpu-keyword-spotter) improves streaming resampling, timing measurement and reliability. Read [analysis and implementation links](docs/collaborator-optimizations.md) for the documented differences. It is a separate repo, not merged here.

## Benchmarks

| Metric | Google original (60 s) | Collaborator modified (60 s) |
| --- | --- | --- |
| Median Edge TPU invoke | 1.458 ms | 1.415 ms |
| Mean compute | 3.415 ms | 3.286 ms |
| Mean audio wait | 326.18 ms | 325.88 ms |

These measurements are from the collaborator's public CSV logs, after warm-up removal. The audio acquisition interval dominates latency; the small invocation difference is not a demonstrated model speedup. [All four runs](benchmarks/collaborator_timing_summary.csv) and [methodology](docs/collaborator-optimizations.md) are included. The local [58-event log](benchmarks/voice_command_events.csv) records accepted actions, not all inference windows or recognition accuracy. Timestamps have been stripped.

The [Raspberry Pi 5 synthetic test](docs/raspberry-pi-validation.md) reports 330 successful invocations including warm-up, with 300 steady-state calls around 0.92 ms (reported). The raw Pi script and rows were not recovered; real speech and command execution on Raspberry Pi are not claimed.

## Setup and historical reproduction

The Windows experiment used Python 3.9, NumPy 1.x, PyAudio, TFLite runtime and the official [Coral runtime](https://coral.ai/docs/accelerator/get-started/). [requirements-windows.txt](requirements-windows.txt) records historical dependencies; compatible PyCoral/TFLite wheels and system microphone drivers must be installed for the target OS, and may require manual setup. Obtain the model from the [model inventory](models/README.md). The historical `run_model.py` is the original model runner. `run_custom_voice_control.py` is the Windows-specific project runner; inspect its actions and command mappings first, use deliberate local tests, and keep other applications out of focus. Upstream Snake-game assets are not included. Only the user should start a microphone capture in their own environment.

## Contributions and scope

The source and results are archived, not a production assistant. Python source was statically parsed; no microphone, keyboard control, physical Coral or Raspberry Pi test was run during publication. Third-party and collaborator credits are in [NOTICE.md](NOTICE.md), and Google's upstream license is included. Personal project reports, private audio/video and model binaries of unverified redistribution rights have been excluded.
