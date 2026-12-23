# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.

| Case | Workers | Rust (ms) | QBLAS scalar (ms) | QBLAS SIMD (ms) | Aer (ms) | Aer/Rust | Aer/QBLAS scalar | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16q-f32-dense_local-4d-101 | 2 | 1.615 | 1.587 | 0.946 | 2.095 | 1.33× | 1.30× | 2.19× | passed |
| 16q-f32-random_matching-4d-101 | 2 | 2.224 | 2.227 | 2.260 | 3.900 | 1.75× | 1.73× | 1.73× | passed |
| 16q-f32-qaoa_ring-4d-101 | 2 | 4.652 | 5.297 | 4.367 | 8.089 | 1.75× | 1.69× | 1.86× | passed |
| 16q-f64-dense_local-4d-101 | 2 | 1.773 | 1.665 | 1.110 | 2.130 | 1.21× | 1.29× | 1.91× | passed |
| 16q-f64-random_matching-4d-101 | 2 | 2.149 | 2.154 | 2.186 | 3.861 | 1.79× | 1.80× | 1.78× | passed |
| 16q-f64-qaoa_ring-4d-101 | 2 | 3.826 | 3.961 | 3.966 | 7.106 | 1.87× | 1.80× | 1.79× | passed |
| 22q-f32-dense_local-4d-101 | 2 | 63.509 | 65.093 | 26.401 | 102.706 | 1.63× | 1.58× | 3.92× | passed |
| 22q-f32-random_matching-4d-101 | 2 | 76.753 | 76.927 | 76.973 | 204.504 | 2.66× | 2.66× | 2.66× | passed |
| 22q-f32-qaoa_ring-4d-101 | 2 | 185.110 | 186.075 | 184.922 | 496.303 | 2.68× | 2.66× | 2.68× | passed |
| 22q-f64-dense_local-4d-101 | 2 | 88.878 | 71.115 | 40.870 | 98.965 | 1.11× | 1.39× | 2.43× | passed |
| 22q-f64-random_matching-4d-101 | 2 | 90.397 | 92.000 | 91.559 | 231.541 | 2.55× | 2.53× | 2.52× | passed |
| 22q-f64-qaoa_ring-4d-101 | 2 | 197.934 | 198.981 | 207.006 | 491.122 | 2.47× | 2.46× | 2.38× | passed |
