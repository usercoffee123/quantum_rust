# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.
A ratio above 1× favors the listed Rust backend.

| Circuit | Qubits | Layers | Precision | Seed | Threads | Circuit depth | Two-qubit gates | State MiB | Rust (s) | QBLAS SIMD (s) | Aer (s) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Ising quench | 26 | 4 | F32 | 101 | 4 | 29 | 164 | 512 | 3.068443 | 1.796182 | 8.507832 | 2.77× | 4.75× | passed |
