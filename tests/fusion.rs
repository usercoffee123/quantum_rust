use qiskit_rust::{
    Amplitude, CompileOptions, CompiledCircuit, Complex16, Complex32, Complex64, CpuExecutor, Gate,
    TypedStateVector,
};

fn compile(n: usize, gates: &[Gate]) -> CompiledCircuit {
    CompiledCircuit::with_options(
        n,
        gates,
        CompileOptions {
            optimize_cx: false,
            fusion: true,
        },
    )
    .unwrap()
}

fn compare<A: Amplitude>(n: usize, gates: &[Gate], tolerance: f64) {
    compare_from::<A>(n, &[], gates, tolerance);
}

fn compare_from<A: Amplitude>(n: usize, preparation: &[Gate], gates: &[Gate], tolerance: f64) {
    let circuit = compile(n, gates);
    assert!(circuit.stats().fused_blocks > 0);
    assert!(circuit.stats().execution_operations < gates.len());
    let mut reference = TypedStateVector::<A>::new(n).unwrap();
    reference.apply_all(preparation).unwrap();
    reference.apply_all(gates).unwrap();
    for threads in [1, 4] {
        let executor = CpuExecutor::new(threads)
            .unwrap()
            .with_parallel_threshold(0);
        let mut state = TypedStateVector::<A>::new(n).unwrap();
        state.apply_all(preparation).unwrap();
        executor.run_compiled(&mut state, &circuit).unwrap();
        let error = state
            .amplitudes()
            .iter()
            .zip(reference.amplitudes())
            .map(|(a, b)| (a.as_complex64() - b.as_complex64()).norm())
            .fold(0.0, f64::max);
        assert!(
            error < tolerance,
            "n={n}, threads={threads}, precision={:?}, error={error}",
            A::PRECISION
        );
        assert!((state.norm_sqr() - reference.norm_sqr()).abs() < 10.0 * tolerance);
    }
}

fn pair_gates(a: usize, b: usize) -> Vec<Gate> {
    vec![
        Gate::H { target: a },
        Gate::Ry {
            target: b,
            theta: 0.31,
        },
        Gate::Cx {
            control: b,
            target: a,
        },
        Gate::Rz {
            target: a,
            theta: -0.83,
        },
        Gate::S { target: b },
        Gate::T { target: a },
        Gate::Cz {
            control: a,
            target: b,
        },
        Gate::Rx {
            target: b,
            theta: 0.73,
        },
        Gate::Y { target: a },
        Gate::Cx {
            control: a,
            target: b,
        },
        Gate::Z { target: b },
        Gate::X { target: a },
    ]
}

#[test]
fn fused_pairs_cover_bit_orders_strides_and_precisions() {
    // Includes small stripes, within-chunk splits, large strides and highest bit.
    for (n, a, b) in [(2, 0, 1), (5, 4, 0), (14, 0, 13), (14, 13, 12), (14, 2, 9)] {
        let mut gates: Vec<_> = (0..n)
            .map(|target| Gate::Ry {
                target,
                theta: 0.51 + target as f64 * 0.03,
            })
            .collect();
        gates.extend(pair_gates(a, b));
        compare::<Complex64>(n, &gates, 1e-12);
        compare::<Complex32>(n, &gates, 3e-6);
        compare::<Complex16>(n, &gates, 3e-3);
    }
}

#[test]
fn native_matrix_pairs_merge_only_across_disjoint_gates() {
    let gate = |targets: [usize; 2]| {
        let one = Complex64::new(1., 0.);
        let i = Complex64::new(0., 1.);
        let z = Complex64::new(0., 0.);
        Gate::U2 {
            targets,
            matrix: Box::new([[z, i, z, z], [z, z, one, z], [z, z, z, -i], [one, z, z, z]]),
        }
    };
    let prep: Vec<_> = (0..4)
        .map(|target| Gate::Ry {
            target,
            theta: 0.41 * (target + 1) as f64,
        })
        .collect();
    let gates = [
        gate([3, 0]),
        gate([1, 2]),
        gate([0, 3]),
        gate([2, 3]),
        gate([3, 0]),
    ];
    let plan = compile(4, &gates);
    assert_eq!(plan.stats().fused_blocks, 1);
    assert_eq!(plan.stats().execution_operations, 4);
    compare_from::<Complex64>(4, &prep, &gates, 1e-12);
    compare_from::<Complex32>(4, &prep, &gates, 3e-6);
}

#[test]
fn compact_fp32_dense_pairs_match_serial_across_high_wires() {
    let half = Complex64::new(0.5, 0.0);
    let imaginary_half = Complex64::new(0.0, 0.5);
    let matrix = [
        [half, half, half, half],
        [half, imaginary_half, -half, -imaginary_half],
        [half, -half, half, -half],
        [half, -imaginary_half, -half, imaginary_half],
    ];
    let gates = [[0, 1], [0, 12], [1, 13], [15, 0], [13, 14], [15, 14]].map(|targets| Gate::U2 {
        targets,
        matrix: Box::new(matrix),
    });
    let preparation: Vec<_> = (0..16)
        .map(|target| Gate::Ry {
            target,
            theta: 0.51 + target as f64 * 0.03,
        })
        .collect();
    let circuit = compile(16, &gates);
    let run = |threads| {
        let executor = CpuExecutor::new(threads)
            .unwrap()
            .with_parallel_threshold(0);
        let mut state = TypedStateVector::<Complex32>::new(16).unwrap();
        state.apply_all(&preparation).unwrap();
        executor.run_compiled(&mut state, &circuit).unwrap();
        state
    };
    let serial = run(1);
    for threads in [2, 4, 8] {
        let parallel = run(threads);
        assert!(
            parallel.amplitudes() == serial.amplitudes(),
            "threads={threads}"
        );
    }
}

#[test]
fn one_qubit_composition_preserves_phase_and_nonunitary_matrices() {
    let gates = vec![
        Gate::H { target: 0 },
        Gate::Rz {
            target: 0,
            theta: 0.82,
        },
        Gate::U {
            target: 0,
            matrix: [
                [Complex64::new(0.0, 0.5), Complex64::new(0.2, -0.1)],
                [Complex64::new(-0.3, 0.4), Complex64::new(0.7, 0.0)],
            ],
        },
        Gate::Ry {
            target: 0,
            theta: -1.1,
        },
    ];
    for target in [0, 13] {
        let mut shifted = gates.clone();
        for gate in &mut shifted {
            match gate {
                Gate::H { target: t }
                | Gate::Rz { target: t, .. }
                | Gate::U { target: t, .. }
                | Gate::Ry { target: t, .. } => *t = target,
                _ => unreachable!(),
            }
        }
        compare::<Complex64>(target + 1, &shifted, 1e-12);
        compare::<Complex32>(target + 1, &shifted, 3e-6);
        compare::<Complex16>(target + 1, &shifted, 3e-3);
    }
}

#[test]
fn mixed_blocks_and_dense_state_match_unfused_execution() {
    let mut gates: Vec<_> = (0..6)
        .map(|target| Gate::Ry {
            target,
            theta: 0.6 + target as f64 * 0.1,
        })
        .collect();
    for i in 0..20 {
        gates.extend(pair_gates(i % 6, (i + 1 + i / 6) % 6));
    }
    compare::<Complex64>(6, &gates, 1e-12);
    compare::<Complex32>(6, &gates, 1e-5);
    compare::<Complex16>(6, &gates, 2e-2);
}

#[test]
fn sparse_blocks_remain_specialized_and_invalid_source_is_rejected() {
    let pure = vec![
        Gate::Cx {
            control: 0,
            target: 1
        };
        100
    ];
    assert_eq!(compile(2, &pure).stats().fused_blocks, 0);
    let diagonal = vec![
        Gate::Rz {
            target: 0,
            theta: 0.2,
        },
        Gate::Cz {
            control: 0,
            target: 1,
        },
        Gate::T { target: 1 },
        Gate::Z { target: 0 },
    ];
    assert_eq!(compile(2, &diagonal).stats().fused_blocks, 0);
    let identity = CompiledCircuit::with_options(
        2,
        &pure,
        CompileOptions {
            optimize_cx: true,
            fusion: true,
        },
    )
    .unwrap();
    assert_eq!(identity.stats().execution_operations, 0);
    let mut bad = pair_gates(0, 1);
    bad.push(Gate::Rx {
        target: 2,
        theta: 0.2,
    });
    assert!(
        CompiledCircuit::with_options(
            2,
            &bad,
            CompileOptions {
                optimize_cx: false,
                fusion: true
            }
        )
        .is_err()
    );
    // Overflow in composed FP64 coefficients leaves source gates intact.
    let huge = Gate::U {
        target: 0,
        matrix: [
            [Complex64::new(1e300, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(1e300, 0.0)],
        ],
    };
    assert_eq!(compile(1, &[huge.clone(), huge]).stats().fused_blocks, 0);
}

#[test]
fn selected_precision_validation_precedes_any_mutation() {
    let mut gates = pair_gates(0, 1);
    gates.push(Gate::U {
        target: 0,
        matrix: [
            [Complex64::new(1e100, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        ],
    });
    let compiled = compile(2, &gates);
    let mut state = TypedStateVector::<Complex32>::new(2).unwrap();
    let before = state.amplitudes().to_vec();
    assert!(
        CpuExecutor::new(4)
            .unwrap()
            .run_compiled(&mut state, &compiled)
            .is_err()
    );
    assert_eq!(before, state.amplitudes());
}

#[test]
fn composed_coefficient_overflow_falls_back_to_source_at_execution() {
    let gate = Gate::U {
        target: 0,
        matrix: [
            [Complex64::new(1e20, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(1e20, 0.0)],
        ],
    };
    let gates = vec![gate.clone(), gate];
    let compiled = compile(1, &gates);
    assert_eq!(compiled.stats().fused_blocks, 1);
    let mut reference = TypedStateVector::<Complex32>::new(1).unwrap();
    reference.apply_all(&gates).unwrap();
    let mut actual = TypedStateVector::<Complex32>::new(1).unwrap();
    CpuExecutor::new(4)
        .unwrap()
        .with_parallel_threshold(0)
        .run_compiled(&mut actual, &compiled)
        .unwrap();
    for (a, b) in actual.amplitudes().iter().zip(reference.amplitudes()) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
}

#[test]
fn long_blocks_are_bounded_and_reusable() {
    let gates = vec![
        Gate::Ry {
            target: 0,
            theta: 0.07
        };
        70
    ];
    let compiled = compile(1, &gates);
    assert_eq!(compiled.stats().fused_blocks, 3);
    assert_eq!(compiled.stats().fused_source_gates, 70);
    compare::<Complex64>(1, &gates, 1e-12);
}

fn compare_structured_prepared<A: Amplitude>(
    n: usize,
    a: usize,
    b: usize,
    with_cx: bool,
    tolerance: f64,
) {
    let mut preparation = Vec::new();
    for target in 0..n {
        preparation.push(Gate::Ry {
            target,
            theta: 0.51 + 0.03 * target as f64,
        });
        preparation.push(Gate::Rz {
            target,
            theta: 0.13 * target as f64,
        });
    }
    preparation.push(Gate::Cx {
        control: a,
        target: b,
    });
    for threads in [1, 4] {
        let executor = CpuExecutor::new(threads)
            .unwrap()
            .with_parallel_threshold(0);
        let mut reference = TypedStateVector::<A>::new(n).unwrap();
        reference.apply_all(&preparation).unwrap();
        let mut actual = TypedStateVector::<A>::new(n).unwrap();
        actual.apply_all(&preparation).unwrap();
        for i in 0..12 {
            let angle = 0.17 + i as f64 * 0.29;
            let mut gates = vec![
                Gate::Ry {
                    target: a,
                    theta: angle,
                },
                Gate::Rz {
                    target: a,
                    theta: -0.7 * angle,
                },
                Gate::Ry {
                    target: b,
                    theta: -1.1 * angle,
                },
                Gate::Rz {
                    target: b,
                    theta: 0.9 * angle,
                },
            ];
            if i % 2 == 0 {
                gates.swap(1, 2);
            }
            if with_cx {
                gates.push(if i % 2 == 0 {
                    Gate::Cx {
                        control: a,
                        target: b,
                    }
                } else {
                    Gate::Cx {
                        control: b,
                        target: a,
                    }
                });
            }
            let circuit = compile(n, &gates);
            assert_eq!(circuit.stats().structured_fused_blocks, 1);
            reference.apply_all(&gates).unwrap();
            executor.run_compiled(&mut actual, &circuit).unwrap();
            // Entangle between blocks; the fast kernel must accept arbitrary input.
            let cx = Gate::Cx {
                control: b,
                target: a,
            };
            reference.apply_all(std::slice::from_ref(&cx)).unwrap();
            actual.apply_all(std::slice::from_ref(&cx)).unwrap();
        }
        let error = actual
            .amplitudes()
            .iter()
            .zip(reference.amplitudes())
            .map(|(a, b)| (a.as_complex64() - b.as_complex64()).norm())
            .fold(0.0, f64::max);
        assert!(error < tolerance, "n={n}, threads={threads}, error={error}");
        assert!((actual.norm_sqr() - reference.norm_sqr()).abs() < 10.0 * tolerance);
    }
}

#[test]
fn structured_ry_rz_matches_unfused_across_strides_and_precisions() {
    for (n, a, b) in [(2, 0, 1), (5, 4, 0), (14, 0, 13), (14, 13, 12), (14, 2, 9)] {
        for with_cx in [false, true] {
            compare_structured_prepared::<Complex64>(n, a, b, with_cx, 2e-12);
            compare_structured_prepared::<Complex32>(n, a, b, with_cx, 1e-5);
            compare_structured_prepared::<Complex16>(n, a, b, with_cx, 3e-2);
        }
    }
}

#[test]
fn structured_recognition_preserves_gate_order_and_dense_fallback() {
    let eligible = vec![
        Gate::Ry {
            target: 0,
            theta: 0.41,
        },
        Gate::Rz {
            target: 0,
            theta: 0.32,
        },
        Gate::Ry {
            target: 1,
            theta: -0.71,
        },
        Gate::Rz {
            target: 1,
            theta: -0.29,
        },
    ];
    for mode in 0..6 {
        let mut gates = eligible.clone();
        match mode {
            0 => gates.swap(0, 1), // Rz before Ry must remain dense.
            1 => {
                gates[3] = Gate::Cx {
                    control: 0,
                    target: 1,
                }
            }
            2 => {
                gates[0] = Gate::Rx {
                    target: 0,
                    theta: 0.41,
                }
            }
            3 => {
                gates[3] = Gate::Ry {
                    target: 1,
                    theta: 0.29,
                }
            }
            4 => gates.insert(
                2,
                Gate::Cx {
                    control: 0,
                    target: 1,
                },
            ),
            _ => gates.push(Gate::Cz {
                control: 1,
                target: 0,
            }),
        }
        assert_eq!(compile(2, &gates).stats().structured_fused_blocks, 0);
        compare::<Complex64>(2, &gates, 1e-12);
    }
}

#[test]
fn tiled_execution_preserves_gate_order_and_tile_boundaries() {
    let n = 17;
    let gates = [
        Gate::H { target: 16 },
        Gate::H { target: 0 },
        Gate::Cx {
            control: 0,
            target: 11,
        },
        Gate::S { target: 11 },
        Gate::Cz {
            control: 16,
            target: 0,
        },
        Gate::X { target: 2 },
        Gate::Cx {
            control: 2,
            target: 1,
        },
        Gate::S { target: 1 },
    ];
    let circuit = compile(n, &gates);
    assert_eq!(circuit.stats().tiled_blocks, 2);
    assert_eq!(circuit.stats().tiled_operations, 6);
    let mut reference = TypedStateVector::<Complex64>::new(n).unwrap();
    reference.apply_all(&gates).unwrap();
    for threads in [1, 4] {
        let mut actual = TypedStateVector::<Complex64>::new(n).unwrap();
        CpuExecutor::new(threads)
            .unwrap()
            .run_compiled(&mut actual, &circuit)
            .unwrap();
        assert_eq!(actual.amplitudes(), reference.amplitudes());
    }
}

#[test]
fn dependency_fusion_defers_only_untouched_wires() {
    let n = 17;
    let mut gates = Vec::new();
    for pass in 0..2 {
        for i in 0..4 {
            let theta = 0.21 * (i + pass + 1) as f64;
            let (high, untouched) = if i % 2 == 0 {
                (
                    Gate::Rx { target: 16, theta },
                    Gate::Ry { target: 9, theta },
                )
            } else {
                (
                    Gate::Ry { target: 16, theta },
                    Gate::Rz { target: 9, theta },
                )
            };
            gates.extend([
                high,
                Gate::Ry {
                    target: 0,
                    theta: -0.32 * (i + 1) as f64,
                },
                untouched,
            ]);
        }
        gates.push(if pass == 0 {
            Gate::Cx {
                control: 16,
                target: 0,
            }
        } else {
            Gate::Cz {
                control: 0,
                target: 16,
            }
        });
    }
    let single_layer: Vec<_> = (0..n).map(|target| Gate::H { target }).collect();
    assert_eq!(compile(n, &single_layer).stats().fused_blocks, 0);

    let circuit = compile(n, &gates);
    assert_eq!(circuit.stats().fused_blocks, 3);
    assert_eq!(circuit.stats().fused_source_gates, gates.len());
    assert_eq!(circuit.stats().execution_operations, 3);

    // An unsupported gate on a deferred wire must end the region.
    let mut with_barrier = gates.clone();
    with_barrier.insert(13, Gate::S { target: 9 });
    assert_eq!(compile(n, &with_barrier).stats().fused_blocks, 4);

    let preparation: Vec<_> = (0..n)
        .flat_map(|target| {
            [
                Gate::H { target },
                Gate::Rz {
                    target,
                    theta: 0.31 * target as f64,
                },
            ]
        })
        .collect();
    for sequence in [&gates, &with_barrier] {
        compare_from::<Complex32>(n, &preparation, sequence, 1e-6);
        compare_from::<Complex64>(n, &preparation, sequence, 1e-14);
        compare_from::<Complex16>(n, &preparation, sequence, 2e-3);
    }
}

#[test]
fn dependency_fusion_preserves_order_of_overlapping_controls() {
    let n = 17;
    let wires = [1, 7, 12, 16];
    let controls = [
        Gate::Cx {
            control: 1,
            target: 16,
        },
        Gate::Cx {
            control: 16,
            target: 12,
        },
        Gate::Cz {
            control: 7,
            target: 16,
        },
        Gate::Cx {
            control: 12,
            target: 1,
        },
    ];
    let mut gates = Vec::new();
    for (round, control) in controls.into_iter().enumerate() {
        for (index, target) in wires.into_iter().enumerate() {
            let theta = 0.17 * (1 + round + index) as f64;
            gates.push(Gate::Ry { target, theta });
        }
        for (index, target) in wires.into_iter().rev().enumerate() {
            let theta = -0.11 * (1 + round + index) as f64;
            gates.push(Gate::Rx { target, theta });
        }
        gates.push(control);
    }
    let stats = compile(n, &gates).stats().clone();
    assert_eq!(stats.execution_operations, 5);
    assert_eq!(stats.fused_source_gates, gates.len());

    let preparation: Vec<_> = (0..n).map(|target| Gate::H { target }).collect();
    compare_from::<Complex64>(n, &preparation, &gates, 1e-14);
    compare_from::<Complex32>(n, &preparation, &gates, 1e-6);
}

#[test]
fn wide_dependency_plan_keeps_each_wires_order_and_respects_barriers() {
    let n = 8;
    let mut gates = Vec::new();
    for section in 0..2 {
        for round in 0..20 {
            for op in 0..12 {
                let target = (op + round) % n;
                let theta = (op + 3 * round + 7 * section) as f64 * 0.083;
                gates.push(if op % 2 == 0 {
                    Gate::Rx { target, theta }
                } else {
                    Gate::Ry { target, theta }
                });
            }
            gates.push(Gate::Cx {
                control: round % 4,
                target: round % 4 + 4,
            });
        }
        gates.push(Gate::T { target: 5 });
    }
    let circuit = compile(n, &gates);
    assert_eq!(circuit.stats().wide_dependency_regions, 2);
    assert!(circuit.stats().execution_operations < gates.len() / 2);
    let prep: Vec<_> = (0..n).map(|target| Gate::H { target }).collect();
    compare_from::<Complex64>(n, &prep, &gates, 1e-14);
    compare_from::<Complex32>(n, &prep, &gates, 1e-6);
}

#[test]
fn consecutive_rz_fold_preserves_phase_and_fp16_rounding() {
    fn check<A: Amplitude>(tolerance: f64) {
        let mut gates = Vec::new();
        // Exactly 2π is -I, not I. Keep that sign in the compiled output.
        for theta in [2.0, std::f64::consts::TAU - 2.0] {
            gates.push(Gate::Rz { target: 0, theta });
        }
        gates.push(Gate::Cz {
            control: 0,
            target: 2,
        });
        for theta in [0.91, -0.29, 0.01, 0.30] {
            gates.push(Gate::Rz { target: 2, theta });
        }
        let plan = compile(3, &gates);
        assert_eq!(plan.stats().rz_folded_runs, 2);
        assert_eq!(plan.stats().rz_folded_source_gates, 6);
        assert_eq!(plan.stats().execution_operations, 3);

        let mut expected = TypedStateVector::<A>::new(3).unwrap();
        let mut actual = TypedStateVector::<A>::new(3).unwrap();
        let prep = [Gate::H { target: 0 }, Gate::H { target: 2 }];
        expected.apply_all(&prep).unwrap();
        expected.apply_all(&gates).unwrap();
        actual.apply_all(&prep).unwrap();
        CpuExecutor::new(1)
            .unwrap()
            .run_compiled(&mut actual, &plan)
            .unwrap();
        for (a, b) in actual.amplitudes().iter().zip(expected.amplitudes()) {
            assert!((a.as_complex64() - b.as_complex64()).norm() <= tolerance);
        }
    }
    check::<Complex64>(1e-14);
    check::<Complex32>(1e-6);
    check::<Complex16>(0.0);
    let huge = vec![
        Gate::Rz {
            target: 0,
            theta: f64::MAX,
        },
        Gate::Rz {
            target: 0,
            theta: f64::MAX,
        },
    ];
    assert_eq!(compile(1, &huge).stats().rz_folded_runs, 0);
}

#[test]
fn rz_fold_does_not_break_dense_fusion() {
    let gates = [
        Gate::H { target: 0 },
        Gate::Rz {
            target: 0,
            theta: 0.2,
        },
        Gate::Rz {
            target: 0,
            theta: 0.3,
        },
    ];
    let circuit = compile(1, &gates);
    assert_eq!(circuit.stats().fused_source_gates, gates.len());
    assert_eq!(circuit.stats().execution_operations, 1);
    assert_eq!(circuit.stats().rz_folded_runs, 0);
    compare::<Complex64>(1, &gates, 1e-14);
}

#[test]
fn phase_batches_keep_global_phase_cz_parity_and_fp16_rounding() {
    fn check<A: Amplitude>(n: usize, gates: &[Gate], tolerance: f64) {
        let plan = compile(n, gates);
        assert_eq!(plan.stats().phase_batches, 2);
        assert_eq!(plan.stats().batched_phase_gates, gates.len() - 1);
        assert_eq!(plan.stats().execution_operations, 3);
        let prep: Vec<_> = (0..n)
            .flat_map(|target| {
                [
                    Gate::Ry {
                        target,
                        theta: 0.10 + target as f64 * 0.12,
                    },
                    Gate::Rz {
                        target,
                        theta: -0.32 + target as f64 * 0.02,
                    },
                ]
            })
            .collect();
        let mut expected = TypedStateVector::<A>::new(n).unwrap();
        expected.apply_all(&prep).unwrap();
        expected.apply_all(gates).unwrap();
        for threads in [1, 4] {
            let mut actual = TypedStateVector::<A>::new(n).unwrap();
            actual.apply_all(&prep).unwrap();
            CpuExecutor::new(threads)
                .unwrap()
                .with_parallel_threshold(0)
                .run_compiled(&mut actual, &plan)
                .unwrap();
            for (a, b) in actual.amplitudes().iter().zip(expected.amplitudes()) {
                assert!((a.as_complex64() - b.as_complex64()).norm() <= tolerance);
            }
        }
    }
    for (n, low, high, highest) in [(4, 1, 2, 3), (15, 11, 12, 14)] {
        let mut gates = vec![
            Gate::Z { target: highest },
            Gate::S { target: highest },
            Gate::T { target: low },
            Gate::Rz {
                target: low,
                theta: std::f64::consts::TAU,
            },
            Gate::Rz {
                target: high,
                theta: 1e20,
            },
            Gate::Cz {
                control: high,
                target: highest,
            },
            Gate::Cz {
                control: high,
                target: low,
            },
            Gate::Cz {
                control: low,
                target: 0,
            },
            Gate::Cz {
                control: highest,
                target: 0,
            },
            Gate::Cz {
                control: 0,
                target: highest,
            },
            Gate::X { target: highest },
        ];
        for _ in 0..3 {
            gates.extend([
                Gate::S { target: highest },
                Gate::T { target: highest },
                Gate::Rz {
                    target: highest,
                    theta: -0.36,
                },
            ]);
        }
        check::<Complex64>(n, &gates, 2e-14);
        check::<Complex32>(n, &gates, 1e-6);
        check::<Complex16>(n, &gates, 0.0);
    }
}

#[test]
fn independent_cx_pairs_execute_exact_permutations_without_crossing_barriers() {
    fn check<A: Amplitude + PartialEq>(n: usize, a: usize, b: usize) {
        let cx = |control, target| Gate::Cx { control, target };
        let gates = [
            cx(a, b),
            cx(2, 4),
            cx(b, a),
            cx(4, 2),
            cx(5, 6),
            cx(6, 7),
            cx(5, 6), // These overlapping pairs must stay in order.
            cx(2, 4),
            Gate::Z { target: b },
            cx(b, a),
            cx(a, b),
        ];
        let compiled = compile(n, &gates);
        assert_eq!(compiled.stats().linear_pair_blocks, 3);
        assert_eq!(compiled.stats().execution_operations, 7);
        let prep: Vec<_> = (0..n)
            .flat_map(|target| {
                [
                    Gate::Rx {
                        target,
                        theta: 0.41 + 0.17 * target as f64,
                    },
                    Gate::Rz {
                        target,
                        theta: -0.31 - 0.29 * target as f64,
                    },
                ]
            })
            .collect();
        let mut expected = TypedStateVector::<A>::new(n).unwrap();
        expected.apply_all(&prep).unwrap();
        expected.apply_all(&gates).unwrap();
        for threads in [1, 4] {
            let mut actual = TypedStateVector::<A>::new(n).unwrap();
            actual.apply_all(&prep).unwrap();
            CpuExecutor::new(threads)
                .unwrap()
                .with_parallel_threshold(0)
                .run_compiled(&mut actual, &compiled)
                .unwrap();
            assert_eq!(expected.amplitudes(), actual.amplitudes());
        }
    }
    for (n, a, b) in [(8, 0, 1), (15, 14, 1), (15, 13, 14)] {
        check::<Complex64>(n, a, b);
        check::<Complex32>(n, a, b);
        check::<Complex16>(n, a, b);
    }
}

#[test]
fn parity_phase_batches_match_unfused_across_tiles_and_preserve_fp16() {
    fn check<A: Amplitude>(n: usize, gates: &[Gate], operations: usize, tolerance: f64) {
        let plan = compile(n, gates);
        assert_eq!(plan.stats().phase_batches, 2);
        assert_eq!(plan.stats().execution_operations, operations);
        let prep: Vec<_> = (0..n).map(|target| Gate::H { target }).collect();
        let mut reference = TypedStateVector::<A>::new(n).unwrap();
        reference.apply_all(&prep).unwrap();
        reference.apply_all(gates).unwrap();
        for threads in [1, 4] {
            let mut state = TypedStateVector::<A>::new(n).unwrap();
            state.apply_all(&prep).unwrap();
            CpuExecutor::new(threads)
                .unwrap()
                .with_parallel_threshold(0)
                .run_compiled(&mut state, &plan)
                .unwrap();
            for (a, b) in state.amplitudes().iter().zip(reference.amplitudes()) {
                assert!((a.as_complex64() - b.as_complex64()).norm() <= tolerance);
            }
        }
    }

    let mut gates = Vec::new();
    for block in 0..2 {
        if block != 0 {
            gates.push(Gate::H { target: 13 });
        }
        for (control, target) in [(1, 0), (13, 11), (10, 14), (13, 14)] {
            let cx = Gate::Cx { control, target };
            gates.extend([
                cx.clone(),
                Gate::Rz {
                    target,
                    theta: 6.33,
                },
                cx,
                Gate::Rz {
                    target: control,
                    theta: -0.26,
                },
                Gate::Cz {
                    control: target,
                    target: 12,
                },
            ]);
        }
    }
    check::<Complex64>(15, &gates, 3, 1e-14);
    check::<Complex32>(15, &gates, 3, 1e-7);
    check::<Complex16>(15, &gates, 3, 0.);

    // The CZ introduces a fifth high wire before the final parity rotation.
    let mut wide = Vec::new();
    for target in 12..17 {
        if target == 16 {
            wide.push(Gate::Cz { control: 1, target });
        }
        let cx = Gate::Cx { control: 2, target };
        wide.extend([
            cx.clone(),
            Gate::Rz {
                target,
                theta: -0.08 * target as f64,
            },
            cx,
        ]);
    }
    check::<Complex64>(17, &wide, 2, 1e-14);
    check::<Complex32>(17, &wide, 2, 1e-7);
    check::<Complex16>(17, &wide, 2, 0.);
}
