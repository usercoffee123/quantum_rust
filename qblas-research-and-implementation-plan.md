# QBLAS: Research and implementation plan

**Working title:** qblas — a portable, quantum-focused complex numerical kernel library for Rust\
**Objective:** accelerate an existing Rust state-vector quantum simulator and demonstrate reproducible performance improvements over Qiskit Aer.\
**Primary platforms:** x86-64 AVX2/FMA and ARM64 NEON (including Apple Silicon). AVX-512 follows after the baseline backends have been validated.\
**Status:** research and proposed engineering plan; no performance results are claimed.

## Executive recommendation

Build a small, standalone CPU-first complex numerical kernel library rather than attempting to reimplement the complete BLAS specification. Preserve the caller's state-vector representation and ownership. Prioritize the operations used by quantum simulators, not generic large-matrix throughput.

The main opportunity is reducing memory passes over the exponentially large state vector, combined with specialized arithmetic, target-aware SIMD, in-place updates, efficient indexing, and adaptive parallelism.

The proposed implementation should:

- Support both complex single and double precision.
- Be native Rust, with no mandatory C/Fortran numerical dependency.
- Provide a zero-copy integration interface to the existing simulator.
- Implement efficient dense 2×2 and 4×4 quantum gates first.
- Provide dedicated diagonal, controlled, permutation, and Pauli operations.
- Offer a scalar fallback and runtime-selected SIMD implementations.
- Keep threading optional and configurable through a caller-owned execution context.
- Add optional cache-aware execution of multiple gates.
- Compare against optimized Qiskit Aer, qsim, Qulacs, and the existing Rust simulator.

A smaller binary, fewer dependencies, and simpler distribution are secondary benefits. Removing unused real-valued operations alone does not inherently make retained complex kernels faster. Static linking and dead-code elimination may already remove unused functions; measure the actual deployed artifact.

## 1. Context: where state-vector simulation is used

State-vector simulation represents a pure n-qubit quantum state by a vector of 2^n complex amplitudes. The simulator evolves that vector by applying gates or time-evolution operators.

Applications include:

- Simulating arbitrary ideal quantum circuits.
- Algorithm development, validation, debugging, and reference calculations.
- Variational quantum algorithms such as VQE and QAOA.
- Quantum machine learning and parameterized circuits.
- Quantum chemistry and Hamiltonian time evolution.
- Exact amplitude, probability, and expectation-value calculations, subject to numerical precision.
- Noisy simulation through stochastic pure-state quantum trajectories.

Other simulation methods have different tradeoffs:

| Method | Typical use | Limitation or advantage |
|---|---|---|
| State vector | Arbitrary pure-state circuits | General exact evolution; exponential 2^n state storage |
| Density matrix | Exact mixed-state and noise evolution | Typically 4^n complex elements |
| Stabilizer | Clifford circuits | Efficient for applicable gate sets; not general arbitrary non-Clifford circuits |
| Matrix product state | Low-entanglement states | Resource use depends on bond dimension and truncation policy |
| Tensor networks | Circuits with favorable contraction structure | Cost depends on contraction order and network structure |
| Quantum trajectories | Stochastic modeling of noise | Multiple pure-state runs estimate ensemble properties |
| Sparse state vector | States with few nonzero amplitudes | Can lose its advantage as the state becomes dense |

The library's complex operations may later support other simulation methods, but state-vector execution is the initial design target.

### State size and memory bandwidth

| Qubits | Complex32 (8 bytes/amplitude) | Complex64 (16 bytes/amplitude) |
|---:|---:|---:|
| 20 | 8 MiB | 16 MiB |
| 24 | 128 MiB | 256 MiB |
| 25 | 256 MiB | 512 MiB |
| 26 | 512 MiB | 1 GiB |
| 28 | 2 GiB | 4 GiB |
| 30 | 8 GiB | 16 GiB |
| 32 | 32 GiB | 64 GiB |

For a state of N = 2^n amplitudes, each b bytes, a generic complete in-place update logically reads and writes approximately 2Nb bytes. At 28 qubits in double precision, this is 8 GiB of data traffic per full pass. At a sustained 100 GB/s, the idealized time to move those bytes is about 86 ms, before computation and other overheads.

Small gates are frequently bandwidth-limited, while large fused gates become more compute-intensive. A k-qubit dense gate has dimension d = 2^k and applies d×d matrix-vector products to 2^(n-k) amplitude groups. Using the nominal count of eight real floating-point operations per complex multiply-accumulate, subtracting the first unnecessary accumulation, arithmetic work is approximately N(8d-2) real FLOPs. Approximate arithmetic intensity for complex single precision is 2^(k-1) FLOP/byte, excluding gate-matrix traffic and implementation overhead.

| Gate width | Local matrix | Independent groups |
|---:|---:|---:|
| 1 | 2×2 | 2^(n-1) |
| 2 | 4×4 | 2^(n-2) |
| 3 | 8×8 | 2^(n-3) |
| 4 | 16×16 | 2^(n-4) |
| 5 | 32×32 | 2^(n-5) |

See the [qsim implementation research](https://lss.fnal.gov/archive/2021/conf/fermilab-conf-21-593-qis.pdf) and [NVIDIA cuStateVec overview](https://developer.nvidia.com/blog/accelerating-quantum-circuit-simulation-with-nvidia-custatevec).

## 2. Competitive landscape

| Simulator | Main relevant techniques | Lessons for qblas |
|---|---|---|
| [Qiskit Aer](https://github.com/Qiskit/qiskit-aer) | C++ specialized state-vector kernels, AVX2, OpenMP, fusion | Primary performance baseline |
| [Google qsim](https://github.com/quantumlib/qsim) | Blocked SIMD-oriented layout, AVX/FMA, multithreading, gate fusion | Target-aware SIMD, coefficient packing, efficient indexing |
| [Qulacs](https://github.com/qulacs/qulacs) | Named gate specialization, AVX2, bit indexing, OpenMP | Low overhead and interleaved complex optimization |
| [PennyLane Lightning](https://github.com/PennyLaneAI/pennylane-lightning) | Runtime AVX2/AVX-512 dispatch, internal/external wire kernels | Portable dispatch design |
| [QuEST](https://github.com/QuEST-Kit/QuEST) | In-place updates, controlled subspace indexing, CPU/GPU/distributed backends | Safe abstraction and targeted work partitioning |
| [Spinoza](https://github.com/QuState/spinoza) | Pure Rust simulator, split real/imaginary storage, gate-specific operations | Rust-native implementation patterns |
| [Qibo/qibojit](https://github.com/qiboteam/qibo) | JIT-compiled custom operators | Specialization and low overhead |
| [Ferriq](https://crates.io/crates/ferriq-state) | Stride-based kernels, SIMD and structured gate operations | Existing Rust patterns and opportunities |
| [rustatevec](https://github.com/nez0b/rustatevec) | Pluggable backends, bit insertion and reusable abstractions | Differential testing and integration |
| [PRISM-Q](https://crates.io/crates/prism-q) | Reusable scratch and scheduled state-vector execution | Planning and reductions |
| [NVIDIA cuStateVec](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/index.html) | Standalone GPU quantum computational primitives | Conceptual API model, not initial CPU competitor |

A 2026 comparative study reported strong Qulacs performance for smaller circuits and Qiskit for larger tested circuits, but the results were specific to that hardware and selected Grover, QFT, and Quantum Volume workloads. Do not treat the crossover as universal. See [Benchmarking quantum computing statevector simulators on high-performance computing](https://journals.sagepub.com/doi/full/10.1177/00375497261438515).

### Why not simply replace BLAS?

Qiskit's standard Python Statevector class uses NumPy, with conventional numerical multiplication and tensor reshaping. Aer is a separate high-performance implementation that uses custom state-vector kernels, alongside conventional BLAS dependencies where appropriate.

Aer already has specialized kernels, AVX2, OpenMP, and gate fusion. Documentation describes a default state-vector fusion width of five qubits and a threshold of 14 qubits (exact threshold semantics and options should be verified in the benchmarked release). It supports both single and double precision, with double as the default.

A comparison against the basic NumPy Statevector class is not sufficient to establish superiority over Qiskit's optimized simulator.

- [Qiskit Statevector source](https://github.com/Qiskit/qiskit/blob/main/qiskit/quantum_info/states/statevector.py)
- [AerSimulator options](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html)
- [Aer source configuration](https://github.com/Qiskit/qiskit-aer/blob/main/qiskit_aer/backends/aer_simulator.py)

Three workload regimes matter:

1. **Small, cache-resident states:** minimize dispatch, allocations and threading overhead.
2. **Medium states:** optimize SIMD, cache locality and matrix preparation.
3. **Large memory-resident states:** reduce full-state memory passes and saturate bandwidth.

## 3. Source-code audit

The audit inspected selected core source-code files and published program listings. It did not exhaustively inspect every file in every open-source simulator. Some source files were inaccessible, so distinguish verified implementation details from documented or paper-based findings.

### 3.1 Qiskit Aer

Inspected source:

- [qubitvector.hpp, pinned revision e9e928d8](https://github.com/Qiskit/qiskit-aer/blob/e9e928d8/src/simulators/statevector/qubitvector.hpp)
- [indexes.hpp](https://github.com/Qiskit/qiskit-aer/blob/main/src/simulators/statevector/indexes.hpp)
- [fusion.hpp, pinned revision e9e928d8](https://github.com/Qiskit/qiskit-aer/blob/e9e928d8/src/transpile/fusion.hpp)
- [statevector_state.hpp](https://github.com/Qiskit/qiskit-aer/blob/main/src/simulators/statevector/statevector_state.hpp)

Verified techniques:

- Interleaved complex amplitude storage and fixed-size template-specialized groups.
- Runtime AVX2 versus generic transformer selection in the inspected CPU selector.
- Index-zero insertion into compact bit counters using masks, shifts, and OR operations.
- Preservation of original target ordering when generating group indices.
- Separate dense and diagonal dispatch.
- OpenMP parallel loops over independent amplitude groups; configured size threshold.
- Separate real and imaginary reduction accumulators.
- Fixed-size index arrays where target count is known; dynamic indexing helpers use allocated arrays.
- Fusion pipeline with diagonal, one-qubit, two-qubit, and cost-based fusion passes.
- Fused matrix generation using a small unitary simulation.
- Fusion metadata and timing.

The inspected selector did not include dedicated AVX-512 or NEON paths. Dedicated ARM64 kernels are therefore an interesting opportunity, but do not infer the capabilities of every current Aer build from one pinned revision.

Aer already implements cost-based fusion; the proposal must compete with that capability rather than assume Aer has no planner.

### 3.2 Google qsim

Inspected source:

- [simulator_avx.h, pinned revision 7932f78e](https://github.com/quantumlib/qsim/blob/7932f78e/lib/simulator_avx.h)
- [AVX state-space layout reference](https://quantumai.google/reference/cc/qsim/class/qsim/state-space-a-v-x)
- [qsim overview](https://quantumai.google/qsim/overview)

Verified techniques:

- Separate SIMD-friendly real and imaginary blocks (eight real FP32 values followed by eight imaginary values in the AVX state representation).
- Distinct low/high target-qubit paths.
- In-register permutations for low target bits and multiple independent streams for high target bits.
- Precomputed target masks, permutation indices and matrix packing.
- Real/imaginary FMA accumulation with AVX intrinsics.
- BMI2 bit-deposit instructions in supported index paths.
- Direct expectation-value accumulation instead of materializing a full transformed state.
- Architecture-specific kernel implementations behind common gate APIs.

qsim's usual optimized FP32 path must be compared with FP32, not FP64, workloads.

For a drop-in Rust library, preserve caller-owned storage initially. Consider an optional persistent AoSoA layout only if benchmark evidence supports it; avoid repacking the whole state each gate.

### 3.3 Qulacs

Inspected source, revision 1305c706:

- [update_ops_named_X.cpp](https://github.com/qulacs/qulacs/blob/1305c706/src/csim/update_ops_named_X.cpp)
- [update_ops_named_H.cpp](https://github.com/qulacs/qulacs/blob/1305c706/src/csim/update_ops_named_H.cpp)
- [update_ops_named_CNOT.cpp](https://github.com/qulacs/qulacs/blob/1305c706/src/csim/update_ops_named_CNOT.cpp)
- [Published source listing: state.hpp](https://docs.qulacs.org/en/latest/api/program_listing_file__home_docs_checkouts_qulacs-rtd_checkouts_latest_src_cppsim_state.hpp.html)
- [Qulacs paper](https://arxiv.org/abs/2011.13524)

Verified techniques:

- X uses an amplitude swap rather than a general matrix multiplication.
- Low-target X can permute the two interleaved complex64 amplitudes in one AVX register.
- High-target X exchanges contiguous vector-sized amplitude blocks.
- Hadamard uses sum/difference butterflies and real normalization; the SIMD implementation uses permutations and blends.
- CNOT loops over dim/4 active pairs and constructs indices directly using bit masks.
- Distinct CNOT paths for low control and/or target positions.
- Separate SIMD, SVE and scalar-unrolled paths in the named gate code.
- Gate-specific OpenMP thread tuning.
- Interleaved complex64 representation, which shows a blocked SoA layout is not necessary for good SIMD.

The dense-matrix and circuit-optimizer implementation files were not fully retrieved; the published paper and headers document those techniques.

### 3.4 PennyLane Lightning

Inspected source:

- [SingleQubitGateHelper.hpp program listing, v0.25.0](https://docs.pennylane.ai/projects/lightning/en/v0.25.0/api/program_listing_file_pennylane_lightning_src_gates_cpu_kernels_avx_common_SingleQubitGateHelper.hpp.html)
- [AVX2/AVX-512 kernel implementation](https://docs.pennylane.ai/projects/lightning/en/stable/lightning_qubit/development/avx_kernels/implementation.html)
- [Kernel performance tuning](https://docs.pennylane.ai/projects/lightning/en/latest/lightning_qubit/development/kernel_tuning.html)

The helper constructs compile-time tables for internal-register kernels, switches to the external-register implementation for higher target bits, and uses a scalar fallback for very small states. More recent documentation describes hardware-feature and alignment-aware selection of AVX2/AVX-512 kernels.

Use this architectural pattern in Rust: choose once before beginning the hot loop, and implement a scalar path that remains valid without vector hardware or special alignment.

### 3.5 QuEST

Inspected source:

- [cpu_subroutines.cpp, pinned revision 53f8f3a](https://github.com/QuEST-Kit/QuEST/blob/53f8f3ad60e5b0171646ee8250c0e6ea65878b44/quest/src/cpu/cpu_subroutines.cpp)
- [QuEST research paper](https://www.nature.com/articles/s41598-019-47174-9)

Verified techniques:

- Unrolled one- and two-target dense gate kernels.
- Controlled gates enumerate just the matching subspace. Each independent control halves the number of affected amplitude groups.
- Index construction using merged target and control bit masks.
- Compile-time control/target-count specializations.
- Load all source amplitudes before writing the result of an in-place dense operation.
- Thread-private scratch buffers created once per worker for larger gates.
- Separate diagonal and SWAP operations; SWAP touches only the pairs that change.
- Conditional OpenMP execution.

Source comments describe an indexing alternative that worsened measured performance. This reinforces the need to benchmark precomputed offsets versus bit insertion and nested strides rather than assume an optimization always helps.

A [2025 QuEST performance study](https://arxiv.org/html/2506.09198v1) explored interleaved storage, AVX-512, alignment, affinity, prefetching, and NUMA placement. Its reported improvements were relative to the study's particular baseline and must not be presented as speedups against Aer.

### 3.6 Rust simulator ecosystem

**Spinoza:** [gates.rs actual source](https://qustate.github.io/src/spinoza/gates.rs.html), [paper](https://arxiv.org/abs/2303.01493).

- Split real and imaginary state arrays.
- Dedicated named gate and controlled-gate functions.
- Target-zero special cases, high-target stride grouping, compact control indexing.
- Rayon-based parallelism in selected paths.
- Precomputed phase coefficients rather than trigonometry inside the hot loop.

**Ferriq:** [single_qubit.rs](https://docs.rs/ferriq-state/latest/src/ferriq_state/simd/single_qubit.rs.html), [two_qubit.rs](https://docs.rs/ferriq-state/latest/src/ferriq_state/simd/two_qubit.rs.html), [controlled_gates.rs](https://docs.rs/ferriq-state/latest/src/ferriq_state/simd/controlled_gates.rs.html).

- Nested stride traversal and explicit matrix ordering.
- SIMD single-qubit paths and dedicated CNOT/CZ loops.
- Runtime or compile-time SIMD selection depending on operation.
- The inspected AVX2 two-qubit function delegates to the scalar implementation. Do not count it as an optimized 4×4 intrinsic kernel.
- Optimized controlled paths avoid marking every amplitude in a full-sized bookkeeping array.

**rustatevec:** [kernel design](https://nez0b.github.io/rustatevec/design/kernel.html).

- Pluggable backends, zero-bit insertion and stack scratch gathers for multi-target gates.
- Separate reference implementation for differential validation.
- This is documented source material; the full repository subtree was not directly available.

**PRISM-Q:** [state-vector backend source](https://docs.rs/prism-q/latest/src/prism_q/backend/statevector/mod.rs.html).

- Interleaved complex storage.
- Deferred measurement renormalization.
- Reusable scratch storage.
- Scheduled state-vector execution and direct grouped observable accumulation.

### 3.7 Qibo and cache-blocking research

Qibojit's current code was not fully accessible. The authors' [JIT simulation paper](https://quantum-journal.org/papers/q-2022-09-22-814/) describes an illustrative Numba operator using parallel iteration over amplitude pairs, bit insertion, and in-place arithmetic, along with specialized Pauli and SWAP operations.

Other important references:

- [qHiPSTER: High Performance Quantum Simulator](https://arxiv.org/abs/1601.07195): cache blocking and gate clustering.
- [Faster Schrödinger-style quantum simulation](https://arxiv.org/abs/2008.00216): circuit reordering, cache-aware execution, and arithmetic specialization.
- [Queen: scalable quantum simulation](https://arxiv.org/abs/2406.14084): circuit planning and locality; published GPU speedups cannot be transferred directly to CPU comparisons.
- [NVIDIA state-vector algorithms](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/statevector-algorithms.html): fusion, batched states and scaling.

### Core conclusion from the audit

The shared performance pattern is not conventional GEMV calls. It is an integrated kernel that combines indexing, arithmetic, SIMD, memory layout and parallelism, with a separate planner for multi-gate locality.

## 4. Library architecture and drop-in integration

The existing simulator continues to own:

- Circuit and gate representation.
- State-vector allocation and ownership.
- Measurement, reset, randomness, and higher-level circuit semantics.
- The existing reference backend, retained for differential testing.

qblas owns:

- Complex numerical primitives.
- In-place quantum-specific gate kernels.
- Validated target/control indexing and prepared matrices.
- Runtime SIMD dispatch.
- Optional caller-controlled worker scheduling.
- Optional multi-gate execution and fusion.

### Suggested crate structure

```text
qblas/
├── Cargo.toml
├── src/
│   ├── lib.rs
│   ├── complex.rs
│   ├── dispatch.rs
│   ├── execution.rs
│   ├── indexing.rs
│   ├── blas/
│   │   ├── level1.rs
│   │   ├── level2.rs
│   │   └── level3.rs
│   ├── quantum/
│   │   ├── dense.rs
│   │   ├── diagonal.rs
│   │   ├── controlled.rs
│   │   ├── permutation.rs
│   │   ├── expectation.rs
│   │   └── fusion.rs
│   └── kernels/
│       ├── scalar.rs
│       ├── avx2.rs
│       ├── avx512.rs
│       └── neon.rs
├── tests/
│   ├── correctness.rs
│   └── differential.rs
└── benches/
    ├── primitives.rs
    ├── gates.rs
    ├── circuits.rs
    └── comparisons/
        └── qiskit_aer.py
```

### Example proposed zero-copy API

The following signatures are illustrative, not implemented code. Adapt to the existing simulator's complex type and state representation.

```rust
use num_complex::Complex64;

pub fn apply_gate(
    state: &mut [Complex64],
    targets: &[usize],
    matrix: &[Complex64],
    execution: &ExecutionContext,
) -> Result<(), KernelError>;

pub fn apply_1q(
    state: &mut [Complex64],
    target: usize,
    matrix: &[[Complex64; 2]; 2],
) -> Result<(), KernelError>;

pub fn apply_2q(
    state: &mut [Complex64],
    targets: [usize; 2],
    matrix: &[[Complex64; 4]; 4],
) -> Result<(), KernelError>;
```

Equivalent FP32 implementations should accept Complex32 or a constrained generic precision type.

For repeated operations:

```rust
let gate = PreparedGate::new(targets, matrix)?;
backend.apply(&mut state, &gate)?;
```

The prepared gate may store validated target/control positions, sorted traversal targets, original target ordering, offsets, packed coefficients, selected kernels, and scratch requirements.

Optional block API:

```rust
let plan = backend.prepare_block(&operations, &config)?;
backend.execute_block(&mut state, &plan)?;
```

This second integration point is required for fusion and cache-resident execution across multiple gates. A library that sees one gate at a time cannot in general eliminate inter-gate memory passes.

### API safety and compatibility contract

- State slice length must be a nonzero power of two.
- All target and control indices must be valid, unique, and disjoint.
- Define endianness and the ordering of matrix rows/columns relative to target order.
- Support controls on either zero or one.
- Preserve target ordering when using sorted masks for traversal.
- Avoid aliasing and data races; parallel tasks must own disjoint amplitude groups.
- Read all original inputs for a group before writing outputs.
- Validate arguments at the API boundary, avoid repeated validation in the inner loop.
- Use caller-owned buffers or reusable workspace; no full-state temporary storage for supported operations.
- Keep CPU-specific unsafe code isolated, guarded by feature detection, and tested against scalar results.

## 5. Kernel optimization plan

### 5.1 Indexed traversal

A one-qubit gate should iterate exactly N/2 amplitude pairs, not scan all N indices and branch on the target bit.

```rust
let stride = 1usize << q;
let low_mask = stride - 1;
let i0 = (i & low_mask) | ((i & !low_mask) << 1);
let i1 = i0 | stride;
```

For k target qubits, insert k zero bits at the sorted target positions; use target offsets in the specified logical order to enumerate the 2^k entries.

Evaluate:

- Compact bit insertion.
- Nested-stride loops.
- Precomputed offsets and masks for prepared gates.
- BMI2 PDEP on x86 where supported and beneficial.
- Stack scratch or worker-local reusable scratch for multi-target kernels.

For controlled operations directly enumerate only control-active blocks; avoid per-amplitude branching.

### 5.2 Structured gate specialization

| Gate | Optimized operation |
|---|---|
| X | Swap amplitudes |
| Y | Swap with imaginary phase changes |
| Z | Selective sign reversal |
| H | Butterflies and real scaling |
| S, T | Selective complex phase multiplication |
| RZ | Diagonal phase multiplication |
| RX, RY | Simplified two-amplitude rotations |
| CX | Swap pairs with active control |
| CZ | Selectively negate controlled amplitude |
| SWAP | Direct permutation of unequal-bit pairs |
| General U2 | Dense 2×2 local product |
| General U4 | Dense 4×4 local product |
| Multi-control | Restrict traversal to active subspace |
| Pauli observable | Bit-indexed phase and inner-product accumulation |

The first release should prioritize named gates, dense single- and two-qubit gates, controlled gates, and diagonal operations.

### 5.3 Target-position-aware SIMD

A low target bit pairs adjacent or nearby amplitudes. Use register shuffles and permutations.

Example for target bit 0: (0,1), (2,3), (4,5), (6,7).

A high target bit pairs two distant but individually contiguous streams. Process multiple consecutive independent pairs in parallel.

Example for target bit 2: (0,4), (1,5), (2,6), (3,7).

Provide separate kernels for:

- Low target bits inside one SIMD block.
- High target bits outside a block.
- Mixed low/high two-target gates.
- Adjacent and nonadjacent target pairs.
- Controlled and diagonal structures.
- Small state vectors and vector tails.

### 5.4 Architecture backends

| Backend | Width | Complex32 interleaved amplitudes/register | Complex64 interleaved amplitudes/register |
|---|---:|---:|---:|
| AArch64 NEON | 128 bits | 2 | 1 |
| AVX2 | 256 bits | 4 | 2 |
| AVX-512 | 512 bits | 8 | 4 |

Approach:

1. Scalar reference and compiler auto-vectorized loops.
2. AVX2/FMA on x86.
3. AArch64 NEON on ARM64, including Apple Silicon.
4. AVX-512 where profiling shows benefit.

For x86, evaluate coefficient broadcasts, real/imaginary lane swapping, alternating FMA add/subtract, direct permutations, and multiple independent amplitude streams.

For NEON, evaluate interleaved structure loads (for example vld2q_f64) to deinterleave real/imaginary components into registers, followed by FMA and paired stores. Do not require advanced optional ARM extensions or unstable intrinsics for the first production backend.

Runtime SIMD selection should happen outside the hot loop. Use unaligned loads safely or select aligned paths only when alignment is established. Keep the scalar fallback and validate short-vector tails.

AVX-512 does not guarantee a speedup: large-state operations may be limited by memory bandwidth; wider vectors and instruction frequency tradeoffs require measurement.

References: [Rust std::arch](https://doc.rust-lang.org/std/arch/), [AArch64 vld2q_f64](https://doc.rust-lang.org/stable/core/arch/aarch64/fn.vld2q_f64.html), [pulp AArch64 SIMD](https://docs.rs/pulp/latest/aarch64-apple-darwin/pulp/index.html).

### 5.5 Memory representation

First preserve the simulator's existing layout:

- AoS: interleaved complex values, e.g. Vec<Complex64>.
- SoA: separate real/imaginary vectors.
- AoSoA: blocked real/imaginary lanes such as qsim's AVX state.

Use a zero-copy adapter to the actual representation. If a new SIMD-friendly layout proves promising, experiment with it as persistent optional state storage, not full-vector conversion for each gate.

Track runtime, memory traffic, allocation, and conversion cost. Layout transformations must amortize their cost across a meaningful workload.

### 5.6 Parallel execution

- Use caller-owned reusable worker pools or a serial mode.
- Split over independent amplitude groups rather than plain chunks that might leave a high-target gate with too few tasks.
- Tune grain size by operation, precision, thread count, and cache/memory regime.
- For high targets, partition pairs of streams into disjoint ranges.
- Avoid nested oversubscription when the simulator already runs circuits or shots in parallel.
- Measure sustainable bandwidth and stop adding threads when throughput saturates.
- Later investigate affinity, NUMA-local first-touch initialization, and per-worker cache sizing on multi-socket machines.
- On Apple Silicon, evaluate performance and efficiency-core scheduling and thermal behavior.

## 6. Gate fusion and cache-resident execution

This is the strongest longer-term hypothesis for large memory-resident states.

### Three distinct strategies

1. **Dense fusion:** combine nearby gates with a small union of target qubits into a single dense unitary. This avoids passes over state memory but costs additional arithmetic; a k-qubit dense matrix contains 4^k entries.
2. **Structured fusion:** combine compatible diagonal or permutation operations while retaining inexpensive structure.
3. **Temporal cache blocking:** for a group of consecutive compatible operations, process one cache-sized state tile at a time and execute all gates within the tile before moving to the next tile. This avoids forming an excessively large dense matrix.

For a 28-qubit Complex64 state occupying 4 GiB, six full separate gate passes logically transfer about 48 GiB. An ideal compatible tiled execution can reduce the main-memory read/write portion to approximately 8 GiB. This is an idealized traffic illustration, not an actual measured speedup.

### Planning algorithm

- Start with consecutive gate sequences; only reorder operations that provably commute or touch disjoint targets.
- Split at measurements, reset, noise/stochastic branches, and semantics-sensitive barriers.
- A contiguous tile of 2^c amplitudes can directly host gates targeting bit positions below c. High control bits may be constant within the tile and evaluated once.
- Consider scattered-target tilings or scratch gathers only after measuring their cost.
- Preserve structure instead of densifying every operation.
- Tune candidate fused width and tile dimensions according to precision, cache sizes, per-worker sharing domains, backend and target positions.
- Estimate candidate cost using max(bytes / sustained bandwidth, FLOPs / measured throughput) + setup overhead.
- Calibrate the model using benchmark data, not solely nominal peak FLOPS or fixed qubit thresholds.
- Record fusion decisions, setup cost, fused operation widths, and estimated/actual traffic.

See [qHiPSTER](https://arxiv.org/abs/1601.07195) for cache-blocking precedent. Google [qsim hardware guidance](https://quantumai.google/qsim/choose_hw) describes tuning fusion width, so no single universal width should be assumed.

## 7. BLAS scope and dependencies

### Recommended operations

| Operation | BLAS counterpart | Priority |
|---|---|---|
| Complex dot product | CDOTC, ZDOTC | P0 |
| Vector norm | SCNRM2, DZNRM2 | P0 |
| Complex scale | CSCAL, ZSCAL | P0 |
| Vector addition | CAXPY, ZAXPY | P0 |
| Squared-magnitude reductions | Quantum-specific | P0 |
| Indexed in-place matrix-vector | Quantum-specific GEMV | P0 |
| General matrix-vector | CGEMV, ZGEMV | P1 |
| Batched local matrix-vector | Batched GEMV | P1 |
| Small matrix-matrix | CGEMM, ZGEMM | P1 |
| General matrix-matrix | CGEMM, ZGEMM | P2 / optional |
| Copy/swap | COPY, SWAP | As needed |

P0 = essential; P1 = subsequent optimization; P2 = optional after profiling.

Do not implement the entire BLAS/LAPACK interface, real-valued routines, triangular/banded/symmetric decompositions, or GPU kernels before demonstrating demand.

### Dependency strategy

| Crate | Recommendation |
|---|---|
| [num-complex](https://docs.rs/num-complex/latest/num_complex/) | Reuse compatible complex types |
| [pulp](https://docs.rs/pulp/latest/pulp/) | Evaluate portable SIMD abstraction and safe dispatch |
| [rayon](https://docs.rs/rayon/latest/rayon/) | Optional caller-controlled parallelism |
| [gemm](https://docs.rs/gemm/latest/gemm/) | Optional large or fused matrix fallback |
| [matrixmultiply](https://github.com/bluss/matrixmultiply) | Baseline for generic multiply; evaluate experimental complex kernels carefully |
| [faer](https://docs.rs/faer/latest/faer/) | Benchmark/reference general numerical backend; do not require by default |
| [criterion](https://docs.rs/criterion/latest/criterion/) | Development-only microbenchmarks |

Use Cargo features to control optional SIMD, parallelism, general GEMM, and architecture-specific code. Keep default dependencies small and stable Rust compatible where practical.

Measure final executable or shared-library size, compile times, and dependency tree with equivalent release flags. A package archive or rlib size is not the same as a final linked executable size. Compare release builds with consistent LTO, stripping and target settings. Avoid prioritizing size settings that disable important loop vectorization.

## 8. Benchmark strategy: Rust versus Qiskit Aer

### 8.1 Three independent benchmark tiers

| Tier | What to measure | Purpose |
|---|---|---|
| A: Native microkernels | Prepared gates on preallocated states | Measure computational and indexing efficiency |
| B: Circuit executor | Preparsed circuit, state evolution and fusion separately | Measure simulator-core throughput |
| C: End-to-end | Parse, prepare, initialize, execute, extract output | Measure user-facing runtime |

Benchmark the current Rust simulator, scalar qblas, selected SIMD qblas, threaded qblas, and optional planning/fusion variants. Compare against pinned Qiskit Aer and relevant competing simulators. Distinguish Python frontend overhead from native execution time.

### 8.2 Microkernel test matrix

| Operation | Variations |
|---|---|
| Dense gate | Arbitrary 2×2, 4×4, 8×8, 16×16, 32×32 unitary |
| Structured gate | X, Y, Z, H, RX, RY, RZ, S, T |
| Controlled gate | CX, CZ, controlled U, multi-control |
| Permutation | SWAP and bit reordering |
| Level 1 | dotc, nrm2, abs2_sum, scal, axpy |
| Observable | Pauli expectation and inner product |

For each operation, exercise low, middle, high, adjacent/nonadjacent and reversed-order target positions; include controls at low and high positions. Use random normalized states and identical preprepared gate matrices. Avoid timing full-state resets, allocation or input conversion in the kernel-only measurement unless those are explicitly the subject of the benchmark.

### 8.3 Circuit benchmark suite

| Workload | Primary stress | Configuration |
|---|---|---|
| GHZ | Low overhead, controlled swaps | H followed by CX chain |
| QFT | Controlled phases, diagonal and permutations | Direct H/controlled-phase/SWAP circuit |
| Grover | Multi-controlled operations | Fixed oracle and iteration count |
| Random brickwork | Mixed single/two-qubit dense operations | 10 and 30 layers |
| Quantum Volume | Arbitrary two-qubit unitaries | Random disjoint pairing, depth min(n,20) |
| QAOA | Repeated commuting/parameterized gates | Ring RZZ + RX mixer, p=3 and p=10 |
| Hardware-efficient ansatz | Variational mixed-gate workloads | Fixed rotation and entangler layout |
| Structured-only stress | Benefit of special kernels | Diagonal, controlled and permutation-heavy sequences |
| Fusion-friendly stress | Multi-gate locality | Compatible same-support and tile-local sequences |
| Public QASMBench | Reproducibility | Vetted terminal-measurement-only unitary circuits |

[QASMBench](https://github.com/pnnl/QASMBench) includes OpenQASM source files. Candidate cases include qft18, bv14, cat22, ghz23, swap_test25, ising26, and wstate27. Review each circuit for supported gates and measurement/reset behavior; only remove terminal measurement identically when comparing pure-state evolution. Do not silently discard mid-circuit measurements or classical conditions.

### 8.4 Concrete execution matrix

- Smoke tests: 8 and 14 qubits, seed 202601.
- Main microbenchmarks: 12, 18, 22 and 26 qubits.
- Main circuit suite: 8, 14, 18, 22 and 24 qubits.
- Extended: 26–28 qubits where RAM permits, with explicit skipped-run reasons.
- FP32 and FP64 separately.
- Threads: 1 and min(4, available physical cores) as initial portable runs; then 2, 4, 8 and all physical cores for scalability.
- Main seeds: 202601, 202602, 202603.
- Holdout seeds: 202604 and 202605.
- Random brickwork depths: 10 and 30.
- Export generated gate sequences and matrices as a shared JSON or equivalent deterministic interop format; do not generate different circuits independently in each framework.
- Generate random matrices once, such as Haar U2/U4 via QR with phase correction, and serialize actual matrices and ordered targets.

### 8.5 Configure a fair Aer baseline

```python
from qiskit_aer import AerSimulator
from time import perf_counter_ns

backend = AerSimulator(
    method="statevector",
    device="CPU",
    precision="double",
    enable_truncation=False,
    max_parallel_threads=4,
    max_parallel_experiments=1,
    max_parallel_shots=1,
    fusion_enable=True,
    zero_threshold=0,
    seed_simulator=202601,
)

# qc is the prebuilt, semantically identical benchmark circuit.
qc.save_statevector()
start = perf_counter_ns()
result = backend.run(qc, shots=1).result()
end = perf_counter_ns()
sv = result.data(0)["statevector"]
wall_ns = end - start
```

Run single-precision and double-precision cases, fusion enabled and disabled, default Aer configuration and a separately tuned configuration. Pin the actual version/revision and record effective metadata.

Before imports, set appropriate thread limits (e.g. OMP_NUM_THREADS, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1 where applicable). Match the simulator's wall-clock output requirements, precision, initial state, and worker budget.

Measure the Python wall time and result extraction separately. Aer's job timing and Python invocation are not an isolated C++ kernel measurement. For a strong native-kernel superiority claim, use an instrumented pinned Aer C++ harness or otherwise directly measure equivalent native execution.

### 8.6 Correctness tests

- Verify exact gate-to-amplitude mapping, including Qiskit's least-significant-bit qubit-zero convention; see [IBM bit-ordering documentation](https://quantum.cloud.ibm.com/docs/en/qiskit/bit-ordering).
- Compare nonadjacent and reversed target orders.
- Test every small-state target/control position against an independently designed reference implementation.
- Test single/multithreaded, scalar/SIMD, aligned/unaligned, short/tail and large state cases.
- Validate norm preservation for unitary gates and inverse/adjoint round trips.
- Verify normalized, phase-invariant fidelity, maximum absolute amplitude error, L2 error, and norm drift.
- Test measurement and collapse semantics separately.
- For bounded-depth starting cases consider provisional error thresholds of 1−fidelity <= 1e-10 for FP64 and <= 1e-5 for FP32, adjusting according to circuit depth and reference precision.
- Use a structurally different reference algorithm so shared indexing mistakes cannot silently pass all differential tests.
- Use an independent dense FP64 oracle on small cases, and Aer reference results on larger cases.

### 8.7 Measurement methodology

- Warm up and report cold-start timing separately.
- Randomize/interleave benchmark order to reduce temperature and clock bias.
- Use at least ten repetitions for circuit batches and more for short cases; report variance, median, p95, and paired 95% confidence intervals.
- Record exact CPU SKU, cache configuration, RAM, physical/logical cores, SIMD instruction support, OS, compiler and optimization settings, pinned versions, threads, affinity and thermal conditions.
- Measure peak RSS and full-state allocation counts.
- For a full-state update, effective bandwidth = (2 * 2^n * sizeof(complex)) / elapsed seconds, distinguishing this algorithmic traffic from actual measured DRAM traffic.
- Count only the touched amplitudes for selective controlled and diagonal kernels.
- Calibrate against [STREAM](https://www.cs.virginia.edu/stream/ref.html) and a comparable in-place streaming kernel.
- Use Linux perf stat for cycles, instructions, cache events and appropriate memory-controller counters, when supported.
- Use Apple Instruments CPU Counters and profile platform-specific core scheduling and thermal performance.
- Report each architecture separately; do not cherry-pick favorable cases.
- Preserve raw timings, circuit files, source revisions and seeds.

Suggested results record:

```text
platform,cpu,ram,isa,rustc,git,aer_version,precision,mode,case,
qubits,layers,gates,seed,targets,controls,threads,fusion_requested,
fusion_effective,repeat,wall_ns,compile_ns,executor_ns,output_ns,
peak_rss_bytes,algorithmic_bytes,checksum,fidelity,norm_error,pass
```

### 8.8 Proposed acceptance criteria (targets, not forecasts)

| Metric | Proposed goal |
|---|---|
| Geometric-mean speedup | >=1.15× over a preregistered, precision/thread-matched Aer circuit suite |
| Confidence | Lower bound of paired confidence interval above parity |
| Stretch | >=1.30× on selected bandwidth-bound circuit classes |
| Regression | No >10% slowdown on required workload classes without explicit justification |
| Bandwidth | 70–80% or better of comparable calibrated in-place streaming throughput for dense single-qubit gates |
| Memory | No full-state temporary allocations during supported gate updates |
| Correctness | Meets precision- and depth-aware error tolerances |

Treat the numbers as preliminary engineering gates to revisit after profiling the existing simulator.

## 9. Development roadmap

Illustrative 12-week plan for a developer experienced in Rust and numerical programming. Dependencies and profiling outcomes may alter the schedule; phases can overlap only where practical.

| Phase | Approximate weeks | Result |
|---|---|---|
| Baseline and profiling | 1 | Current Rust and Aer reference results |
| Correct scalar implementation | 2–3 | Tested zero-copy primitives |
| Structured gate kernels | 3–4 | Named, controlled and diagonal operations |
| AVX2 | 4–6 | Optimized dense and structured x86 kernels |
| NEON | 6–8 | Optimized ARM64 and Apple Silicon kernels |
| Parallel execution | 7–8 | Adaptive, caller-controlled threading |
| Fusion and blocking | 9–11 | Optional multi-gate execution |
| Integration and tuning | 11–12 | Reproducible benchmark report |

### Phase 1 — Baseline and integration

- [ ] Inspect the existing simulator's complex types, state layout, bit order, execution model, and gate interface.
- [ ] Profile gate kernels, allocations, dispatch and threading.
- [ ] Implement the shared deterministic benchmark harness.
- [ ] Run baseline current Rust and pinned Qiskit Aer comparisons.
- [ ] Create a separate crate with a feature-gated backend adapter.

### Phase 2 — Scalar baseline and structured operations

- [ ] Implement FP32/FP64 level-1 numerical primitives.
- [ ] Implement in-place 2×2 and 4×4 dense kernels.
- [ ] Implement target indexing and ordered matrix semantics.
- [ ] Add specialized named, controlled, diagonal and permutation gates.
- [ ] Provide reusable scratch for larger gate widths.
- [ ] Write independent reference and differential tests.
- [ ] Integrate without full-state copying.

### Phase 3 — SIMD backends

- [ ] Establish compiler-auto-vectorization performance.
- [ ] Implement AVX2/FMA low/high/mixed target kernels.
- [ ] Implement ARM64 NEON equivalents.
- [ ] Evaluate explicit intrinsics versus pulp.
- [ ] Test runtime dispatch, memory alignment and tails.
- [ ] Add AVX-512 only after evidence supports it.

### Phase 4 — Parallel execution

- [ ] Add a caller-supplied execution context/pool.
- [ ] Partition independent amplitude groups safely.
- [ ] Tune thresholds and grain size per gate and state size.
- [ ] Measure thread scaling, bandwidth saturation and overhead.
- [ ] Test high-target workloads that do not naturally align with simple contiguous chunk partitioning.

### Phase 5 — Planner and cache locality

- [ ] Implement prepared gate objects with reusable metadata.
- [ ] Add small dense fusion and structured fusion.
- [ ] Implement cache-resident multi-gate blocks.
- [ ] Add experimentally calibrated planning cost model.
- [ ] Integrate optional block execution with simulator.
- [ ] Test correctness across fusion boundaries, controls and stochastic operations.

### Phase 6 — Validation and release

- [ ] Run complete differential correctness suite.
- [ ] Run portable x86 and Apple Silicon benchmarks.
- [ ] Compare against tuned Aer and other appropriate competitors.
- [ ] Record unfavorable results and regressions as well as wins.
- [ ] Measure binary size, dependencies, build time and memory.
- [ ] Publish benchmark sources and reproducible raw results.
- [ ] Document integration APIs, numerical behavior, backend selection and feature flags.

## 10. Ranking and go/no-go decisions

| Optimization | Importance | Complexity |
|---|---|---|
| Zero-copy in-place execution | Very high | Low |
| Specialized 2×2 kernels | Very high | Medium |
| Specialized 4×4 kernels | Very high | Medium |
| Direct controlled subspace indexing | High | Medium |
| NEON optimization | High | Medium–high |
| Adaptive threading | High | Medium |
| Cache-resident gate execution | Very high | High |
| Hardware-calibrated fusion | High | High |
| AVX-512 | Hardware-dependent | Medium–high |
| Smaller executable | Secondary | Low–medium |
| Full traditional BLAS API | Low for this workload | High |

First prove that the current simulator spends meaningful time in gate kernels. Implement a zero-copy scalar path and validate it. Then benchmark three key kernels — dense 2×2, dense 4×4, and diagonal — before expanding the backend.

If the optimized single-gate code already saturates memory bandwidth, spend effort on reducing passes with multi-gate cache blocking rather than only optimizing arithmetic. If small circuits dominate, focus on preparing operations and eliminating overhead.

Do not build the entire library before demonstrating that a small set of optimized kernels improves the user's simulator.

## 11. Research scope and limitations

The research rounds used eight distinct agents, four focused on selected source-code audits, and a dedicated benchmarking track. The source review covered major relevant simulators and several Rust implementations, but was not an exhaustive examination of every open-source simulator or repository file. Where source access was incomplete, official documentation and research papers supplied supplemental context.

The user's existing simulator repository and state layout were not supplied or inspected. The drop-in API, crate architecture, schedule, and performance goals are proposed decisions, not guarantees or implemented code. No benchmark was executed against the user's Rust simulator or Aer during this research.

The recommended next step is to inspect the simulator, add the controlled benchmark harness and implement the first zero-copy scalar/AVX2/NEON kernels. Publish performance claims only after matched, reproducible measurements.
