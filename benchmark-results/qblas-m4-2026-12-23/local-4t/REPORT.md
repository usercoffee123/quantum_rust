# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.

| Case | Workers | Rust (ms) | QBLAS scalar (ms) | QBLAS SIMD (ms) | Aer (ms) | Aer/Rust | Aer/QBLAS scalar | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 22q-f32-dense_local-4d-101 | 4 | 43.596 | 43.685 | 17.689 | 61.419 | 1.43× | 1.47× | 3.51× | passed |
| 22q-f32-random_matching-4d-101 | 4 | 56.680 | 54.589 | 56.844 | 159.438 | 2.67× | 2.48× | 2.64× | passed |
| 22q-f32-qaoa_ring-4d-101 | 4 | 135.798 | 143.075 | 150.108 | 497.389 | 3.54× | 3.34× | 3.18× | passed |
| 22q-f64-dense_local-4d-101 | 4 | 72.181 | 56.252 | 32.857 | 77.260 | 1.00× | 1.23× | 2.11× | passed |
| 22q-f64-random_matching-4d-101 | 4 | 64.166 | 64.695 | 64.586 | 143.236 | 2.27× | 2.27× | 2.29× | passed |
| 22q-f64-qaoa_ring-4d-101 | 4 | 133.244 | 132.359 | 140.599 | 304.077 | 2.34× | 2.30× | 2.21× | passed |
