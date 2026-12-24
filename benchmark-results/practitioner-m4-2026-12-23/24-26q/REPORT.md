# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.

| Case | Workers | Layers | Circuit depth | Two-qubit gates | State MiB | Rust (ms) | QBLAS SIMD (ms) | Aer (ms) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 24q-f32-maxcut_qaoa-2d-101 | 4 | 2 | 53 | 72 | 128 | 313.691 | 316.050 | 1103.449 | 3.61× | 3.51× | passed |
| 24q-f32-maxcut_qaoa-4d-101 | 4 | 4 | 105 | 144 | 128 | 522.697 | 522.050 | 1523.182 | 3.03× | 2.93× | passed |
| 24q-f32-ising_quench-2d-101 | 4 | 2 | 17 | 76 | 128 | 361.723 | 284.037 | 909.781 | 2.52× | 3.20× | passed |
| 24q-f32-ising_quench-4d-101 | 4 | 4 | 29 | 152 | 128 | 682.973 | 418.230 | 2287.379 | 2.74× | 5.62× | passed |
| 24q-f32-hardware_vqe-2d-101 | 4 | 2 | 6 | 23 | 128 | 101.782 | 104.896 | 263.020 | 2.54× | 2.51× | passed |
| 24q-f32-hardware_vqe-4d-101 | 4 | 4 | 12 | 46 | 128 | 223.988 | 220.825 | 787.357 | 3.29× | 3.34× | passed |
| 24q-f32-random_su4-2d-101 | 4 | 2 | 2 | 24 | 128 | 245.704 | 96.042 | 456.694 | 1.86× | 4.76× | passed |
| 24q-f32-random_su4-4d-101 | 4 | 4 | 4 | 48 | 128 | 661.037 | 292.516 | 1308.863 | 1.98× | 4.64× | passed |
| 26q-f32-maxcut_qaoa-2d-101 | 4 | 2 | 57 | 78 | 512 | 1480.058 | 1832.148 | 4955.877 | 3.05× | 2.70× | passed |
| 26q-f32-maxcut_qaoa-4d-101 | 4 | 4 | 113 | 156 | 512 | 2872.406 | 2494.956 | 7459.479 | 2.94× | 2.99× | passed |
| 26q-f32-ising_quench-2d-101 | 4 | 2 | 17 | 82 | 512 | 1703.445 | 1603.284 | 5787.326 | 2.78× | 3.61× | passed |
| 26q-f32-ising_quench-4d-101 | 4 | 4 | 29 | 164 | 512 | 2855.922 | 1661.674 | 7897.917 | 2.77× | 4.77× | passed |
| 26q-f32-hardware_vqe-2d-101 | 4 | 2 | 6 | 25 | 512 | 451.832 | 443.241 | 1054.570 | — | — | swapped (system swap grew during the case) |
| 26q-f32-hardware_vqe-4d-101 | 4 | 4 | 12 | 50 | 512 | 809.746 | 772.012 | 2381.027 | — | — | swapped (system swap grew during the case) |
| 26q-f32-random_su4-2d-101 | 4 | 2 | 2 | 26 | 512 | 1048.566 | 419.590 | 1600.447 | 1.53× | 3.60× | passed |
| 26q-f32-random_su4-4d-101 | 4 | 4 | 4 | 52 | 512 | 2032.517 | 892.123 | 3245.378 | 1.63× | 3.76× | passed |
