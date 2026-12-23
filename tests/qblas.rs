use qiskit_rust::{
    Amplitude, CompileOptions, CompiledCircuit, Complex16, Complex32, Complex64, CpuExecutor, Gate,
    KernelBackend, TypedStateVector,
};

fn dense_fixture() -> Vec<Gate> {
    let mut gates = Vec::new();
    for layer in 0..3 {
        for target in 0..4 {
            let theta = 0.19 * (1 + target + 2 * layer) as f64;
            gates.extend([
                Gate::Ry { target, theta },
                Gate::Rz {
                    target,
                    theta: -0.73 * theta,
                },
                Gate::Rx {
                    target,
                    theta: 0.61 * theta,
                },
            ]);
        }
        for control in 0..4 {
            gates.push(Gate::Cx {
                control,
                target: (control + 1) % 4,
            });
        }
    }
    gates.push(Gate::X { target: 16 });
    gates
}

fn check<A: Amplitude>(tolerance: f64) {
    let initial = || {
        let mut state = TypedStateVector::<A>::new(17).unwrap();
        state
            .apply_all(&[Gate::H { target: 0 }, Gate::H { target: 8 }])
            .unwrap();
        state
    };
    let gates = dense_fixture();
    let mut reference = initial();
    reference.apply_all(&gates).unwrap();
    let compiled = CompiledCircuit::with_options(
        17,
        &gates,
        CompileOptions {
            optimize_cx: true,
            fusion: true,
        },
    )
    .unwrap();
    for backend in [
        KernelBackend::Native,
        KernelBackend::QblasScalar,
        KernelBackend::QblasSimd,
    ] {
        let executor = CpuExecutor::new(2)
            .unwrap()
            .with_parallel_threshold(0)
            .with_kernel_backend(backend);
        let mut actual = initial();
        executor.run_compiled(&mut actual, &compiled).unwrap();
        for (&a, &b) in actual.amplitudes().iter().zip(reference.amplitudes()) {
            assert!(
                (a.as_complex64() - b.as_complex64()).norm() < tolerance,
                "{backend:?}"
            );
        }
        if backend == KernelBackend::QblasSimd
            && A::PRECISION != qiskit_rust::Precision::F16
            && qblas::Kernel::detect().vectorized()
        {
            assert_eq!(executor.qblas_wide_blocks(), 1);
        } else {
            assert_eq!(executor.qblas_wide_blocks(), 0);
        }
    }
}

#[test]
fn qblas_compiled_choices_match_unfused_gates() {
    check::<Complex32>(3e-6);
    check::<Complex64>(3e-13);
    check::<Complex16>(3e-3);
}
