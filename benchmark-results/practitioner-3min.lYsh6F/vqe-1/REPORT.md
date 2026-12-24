# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.
A ratio above 1× favors the listed Rust backend.

| Circuit | Qubits | Layers | Precision | Seed | Threads | Circuit depth | Two-qubit gates | State MiB | Rust (s) | QBLAS SIMD (s) | Aer (s) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Hardware-efficient VQE | 26 | 12 | F32 | 101 | 4 | 36 | 150 | 512 | 2.965481 | 2.629011 | 10.951192 | 3.68× | 4.15× | passed |
