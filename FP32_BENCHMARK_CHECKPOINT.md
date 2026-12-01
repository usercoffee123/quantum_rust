# Single-thread FP32 benchmark checkpoint

Snapshot for November 23, 2026. Three of eight 28-qubit comparisons are complete. Rust has finished calibration for a fourth circuit, and Qiskit Aer is timing it.

## Timings so far

| Circuit | Total gates | Rust FP32 (s) | Aer FP32 (s) | 67-probe amplitude check |
|---|---:|---:|---:|---|
| [Rotation global](benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/rotation-global-request.json) | 1,205 | 227.034 | 51.847 | Passed |
| [Rotation local](benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/rotation-local-request.json) | 6,579 | 244.348 | 318.614 | Passed |
| [Entangling global](benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/entangling-global-request.json) | 2,655 | 239.925 | 763.410 | Passed |
| [Entangling local](benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/entangling-local-request.json) | 2,558 | 235.405 | Running | Pending |
| Diagonal global | — | — | — | Queued |
| Diagonal local | — | — | — | Queued |
| Mixed global | — | — | — | Queued |
| Mixed local | — | — | — | Queued |

Each timing is one measured request. Both engines use one CPU thread, FP32 statevectors, and the same ordered gates and probe indices for each circuit. The four-minute target applies to Rust, with an acceptance window of 216–264 seconds. All four Rust timings shown are inside that window. Qiskit is 2.2.3 and Qiskit Aer is 0.17.2. All four families also passed the initial full-state comparison at 10 qubits.

## Remaining work

1. Finish Aer FP32 on the 2,558-gate entangling-local circuit and check its 67 amplitude probes.
2. Calibrate diagonal-global, diagonal-local, mixed-global, and mixed-local on Rust FP32. Save the selected gate lists and time each one in Aer FP32.
3. Verify all eight pairs in the result file. Flag any probe failures or Rust timings outside the acceptance window.

The earlier four-thread and single-thread dual-precision attempts were stopped when the requested configuration changed. This checkpoint covers the single-thread FP32 run.

## Check progress or resume

The [results JSON](benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/results.json) updates after each completed calibration attempt and timing. The [run log](benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/run.log) shows which case is running.

If the active process is interrupted, resume from the repository root with the command below. The runner skips saved timings, so only start it after the current process has exited.

```sh
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  caffeinate -i .venv-rebuild/bin/python -u \
  benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/run.py \
  >> benchmark-results/general-cpu/28q-four-minute-fp32-single-thread/run.log 2>&1
```
