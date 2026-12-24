# RustBackend vs Qiskit Aer CPU

Times are median end-to-end request times. Ratios are medians of paired Aer/Rust times.
A ratio above 1× favors the listed Rust backend.

| Circuit | Qubits | Layers | Precision | Seed | Threads | Circuit depth | Two-qubit gates | State MiB | Rust (s) | QBLAS SIMD (s) | Aer (s) | Aer/Rust | Aer/QBLAS SIMD | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random SU(4) | 26 | 8 | F32 | 101 | 4 | 8 | 104 | 512 | 5.112706 | 1.886093 | 8.236394 | 1.63× | 4.46× | passed |
