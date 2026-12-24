# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.
A ratio above 1× favors the listed Rust backend.

| Circuit | Qubits | Layers | Precision | Seed | Threads | Circuit depth | Two-qubit gates | State MiB | Rust (s) | QBLAS SIMD (s) | Aer (s) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Hardware-efficient VQE | 26 | 9 | F32 | 101 | 4 | 27 | 113 | 512 | 2.184187 | 1.954345 | 7.916741 | 3.60× | 4.01× | passed |
