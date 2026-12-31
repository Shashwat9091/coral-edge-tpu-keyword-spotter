# Raspberry Pi 5 validation

The final research report records a synthetic-input test of the existing TensorFlow Lite keyword model using Raspberry Pi 5 and Coral USB. Three runs of 110 attempted invokes all completed, for 330 successful calls. Ten warm-up calls per run left 300 steady-state samples, with reported per-run mean latency approximately 0.9180 to 0.9195 ms. See [summary](../benchmarks/raspberry_pi_summary.csv).

This experiment checks model invocation on the device; it does not verify real speech recognition, command accuracy, unplug/replug behavior, or an end-to-end Pi audio pipeline. Original Pi benchmark scripts and timing rows were not recovered. This repository provides Windows historical code and the reported Pi result, not a claim of a newly rerun Pi test.
