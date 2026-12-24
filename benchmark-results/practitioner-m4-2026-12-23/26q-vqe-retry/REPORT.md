# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.

| Case | Workers | Layers | Circuit depth | Two-qubit gates | State MiB | Rust (ms) | QBLAS SIMD (ms) | Aer (ms) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 26q-f32-hardware_vqe-2d-101 | 4 | 2 | 6 | 25 | 512 | 425.979 | 446.026 | 1009.461 | — | — | swapped (system swap grew during the case) |
| 26q-f32-hardware_vqe-4d-101 | 4 | 4 | 12 | 50 | 512 | 838.977 | 776.459 | 2746.091 | 3.04× | 3.54× | passed |
