# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.
A ratio above 1× favors the listed Rust backend.

| Circuit | Qubits | Layers | Precision | Seed | Threads | Circuit depth | Two-qubit gates | State MiB | Rust (s) | QBLAS SIMD (s) | Aer (s) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random SU(4) | 26 | 7 | F32 | 101 | 4 | 7 | 91 | 512 | 4.378815 | 1.614086 | 7.058154 | 1.61× | 4.43× | passed |
