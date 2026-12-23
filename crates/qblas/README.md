# QBLAS

QBLAS applies small complex matrices to a caller-owned statevector in place.
Prepare the ordered targets and matrix once, then apply the gate to any
power-of-two state that covers the targets. The first target is the low bit of
each matrix index.

```rust
use qblas::{Complex64 as C, Kernel, PreparedGate64};

fn main() -> Result<(), qblas::KernelError> {
    let x = [[C::ZERO, C::ONE], [C::ONE, C::ZERO]];
    let gate = PreparedGate64::new(&[1], &x)?;
    let mut state = [C::ONE, C::ZERO, C::ZERO, C::ZERO];
    gate.apply(&mut state, Kernel::detect())?;
    assert_eq!(state, [C::ZERO, C::ZERO, C::ONE, C::ZERO]);
    Ok(())
}
```

`PreparedGate32` and `PreparedGate64` support 2×2, 4×4, 8×8, and 16×16
matrices. The default `simd` feature enables runtime selection of AVX2/FMA on
x86-64 and NEON on AArch64. `Kernel::scalar()` selects the portable reference
kernel on every platform. The optional `parallel` feature enables
`apply_with_parallelism` to use the active Rayon pool when independent tiles
fit the state layout.

The `structured::f32` and `structured::f64` modules expose vector reductions,
scaling, addition, and specialized diagonal, controlled, SWAP, and Pauli
operations. They act directly on the interleaved complex state.

Run prepared-gate benchmarks from the workspace root. The three arguments
are the register width, repetition count, and warmup count.

```sh
cargo run --locked --release -p qblas --example gate_bench -- 16 11 2
```
