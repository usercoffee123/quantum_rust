use qiskit_rust::{Complex64, Gate, StateVector, mps::MpsState};

fn word(basis: usize, width: usize) -> Vec<bool> {
    (0..width).map(|wire| basis >> wire & 1 != 0).collect()
}

fn close(a: Complex64, b: Complex64) {
    assert!((a - b).norm() < 1e-10, "got {a}, expected {b}");
}

#[test]
fn nonlocal_complex_circuits_match_dense_amplitudes() {
    let width = 5;
    let mut seed = 9837587u64;
    let mut random = |bound| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) as usize) % bound
    };
    for _ in 0..7 {
        let mut mps = MpsState::new(width).unwrap();
        let mut dense = StateVector::new(width).unwrap();
        for _ in 0..70 {
            let target = random(width);
            let control = (target + 1 + random(width - 1)) % width;
            let theta = (random(633) as f64 - 288.) / 113.;
            let gate = match random(10) {
                0 => Gate::H { target },
                1 => Gate::Rx { target, theta },
                2 => Gate::Ry { target, theta },
                3 => Gate::Rz { target, theta },
                4 => Gate::S { target },
                5 => Gate::Y { target },
                6 => Gate::T { target },
                7 => Gate::Cx { control, target },
                8 => Gate::Cz { control, target },
                _ => {
                    let phase = Complex64::from_polar(1., theta * 0.37);
                    let (s, c) = theta.sin_cos();
                    Gate::U {
                        target,
                        matrix: [
                            [phase * c, -phase.conj() * s],
                            [phase * s, phase.conj() * c],
                        ],
                    }
                }
            };
            dense.apply(&gate).unwrap();
            mps.apply(&gate).unwrap();
        }
        mps.prepare_sampling().unwrap();
        for (index, &expected) in dense.amplitudes().iter().enumerate() {
            close(mps.amplitude(&word(index, width)).unwrap(), expected);
        }
    }
}

#[test]
fn nonlocal_collapse_matches_the_dense_projector() {
    let gates = [
        Gate::Rx {
            target: 2,
            theta: 1.3,
        },
        Gate::Cx {
            control: 2,
            target: 0,
        },
        Gate::H { target: 1 },
        Gate::Cz {
            control: 1,
            target: 2,
        },
        Gate::Rz {
            target: 0,
            theta: -0.98,
        },
    ];
    for (draw, expected) in [(0.1, false), (0.9, true)] {
        let mut mps = MpsState::new(3).unwrap();
        let mut dense = StateVector::new(3).unwrap();
        dense.apply_all(&gates).unwrap();
        for gate in &gates {
            mps.apply(gate).unwrap();
        }
        assert_eq!(mps.measure_z(0, || draw).unwrap(), expected);
        assert_eq!(mps.measure_z(0, || unreachable!()).unwrap(), expected);
        let weight = dense
            .amplitudes()
            .iter()
            .enumerate()
            .filter(|&(index, _)| (index & 1 != 0) == expected)
            .map(|(_, amp)| amp.norm_sqr())
            .sum::<f64>()
            .sqrt();
        for (index, &amplitude) in dense.amplitudes().iter().enumerate() {
            let wanted = if (index & 1 != 0) == expected {
                amplitude / weight
            } else {
                Complex64::ZERO
            };
            close(mps.amplitude(&word(index, 3)).unwrap(), wanted);
        }
        mps.reset_qubit(0, || unreachable!()).unwrap();
        assert!(!mps.measure_z(0, || unreachable!()).unwrap());
        mps.reset_basis(3).unwrap();
        assert_eq!(mps.sample_basis(|| unreachable!()).unwrap(), word(3, 3));
    }
}

#[test]
fn sampling_retains_logical_bit_order_after_routing() {
    let mut mps = MpsState::new(8).unwrap();
    mps.apply(&Gate::H { target: 6 }).unwrap();
    mps.apply(&Gate::Cx {
        control: 6,
        target: 1,
    })
    .unwrap();
    mps.apply(&Gate::X { target: 7 }).unwrap();
    mps.prepare_sampling().unwrap();
    assert_eq!(mps.sample_basis(|| 0.1).unwrap(), word(1 << 7, 8));
    assert_eq!(
        mps.sample_basis(|| 0.9).unwrap(),
        word((1 << 7) | (1 << 6) | (1 << 1), 8)
    );
}

#[test]
fn forty_qubit_shallow_non_clifford_chain_stays_compact() {
    let width = 40;
    let mut mps = MpsState::with_limits(width, 32 << 10, 32 << 10).unwrap();
    for target in 0..width {
        mps.apply(&Gate::Ry {
            target,
            theta: 0.13,
        })
        .unwrap();
    }
    for offset in 0..2 {
        for control in (offset..width - 1).step_by(2) {
            mps.apply(&Gate::Cx {
                control,
                target: control + 1,
            })
            .unwrap();
        }
        for target in 0..width {
            mps.apply(&Gate::Ry {
                target,
                theta: 0.19,
            })
            .unwrap();
            mps.apply(&Gate::Rz {
                target,
                theta: 0.31,
            })
            .unwrap();
        }
    }
    mps.prepare_sampling().unwrap();
    assert!(mps.max_bond_dimension() <= 4);
    assert!(mps.state_bytes() < 32 << 10);
    let mut sample = 87991783u64;
    let mut draw = || {
        sample = sample.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((sample >> 11) as f64) * (1. / (1u64 << 53) as f64)
    };
    let mut ones = 0;
    for _ in 0..128 {
        ones += mps
            .sample_basis(&mut draw)
            .unwrap()
            .iter()
            .filter(|&&bit| bit)
            .count();
    }
    assert!(
        (160..430).contains(&ones),
        "unexpected sampled excitation count {ones}"
    );
}

#[test]
fn budget_failure_preserves_the_logical_state_during_routing() {
    let width = 4;
    let minimum = MpsState::new(width).unwrap().state_bytes();
    assert!(MpsState::with_limits(width, minimum - 1, 4096).is_err());
    let mut mps = MpsState::with_limits(width, minimum, 4096).unwrap();
    mps.apply(&Gate::H { target: 0 }).unwrap();
    assert!(
        mps.apply(&Gate::Cx {
            control: 0,
            target: 3
        })
        .unwrap_err()
        .to_string()
        .contains("memory limit")
    );
    mps.apply(&Gate::X { target: 3 }).unwrap();
    for index in 0..1 << width {
        let expected = if index == 8 || index == 9 {
            std::f64::consts::FRAC_1_SQRT_2
        } else {
            0.
        };
        close(mps.amplitude(&word(index, width)).unwrap(), expected.into());
    }
    let mut small = MpsState::with_limits(width, 4096, 1).unwrap();
    assert!(
        small
            .apply(&Gate::Cx {
                control: 0,
                target: 1
            })
            .unwrap_err()
            .to_string()
            .contains("workspace limit")
    );
}

#[test]
fn cap_and_truncation_report_discarded_weight_and_keep_normalization() {
    use qiskit_rust::program::Program;
    use serde_json::json;

    for options in [
        json!({"matrix_product_state_max_bond_dimension": 1}),
        json!({"matrix_product_state_truncation_threshold": 0.2}),
    ] {
        let mut request = json!({
            "schema_version": 1, "method": "matrix_product_state",
            "num_qubits": 2, "num_clbits": 2, "shots": 64, "seed": 21,
            "instructions": [
                {"op": "gate", "gate": {"gate": "ry", "target": 0, "theta": 0.6}},
                {"op": "gate", "gate": {"gate": "cx", "control": 0, "target": 1}},
                {"op": "measure", "qubit": 0, "bit": 0},
                {"op": "measure", "qubit": 1, "bit": 1}
            ]
        });
        request
            .as_object_mut()
            .unwrap()
            .extend(options.as_object().unwrap().clone());
        let program: Program = serde_json::from_value(request).unwrap();
        let output = program.run().unwrap();
        assert_eq!(output.max_bond_dimension, Some(1));
        assert_eq!(output.counts.unwrap().get("00"), Some(&64));
        assert!((output.mps_discarded_weight.unwrap() - 0.3_f64.sin().powi(2)).abs() < 1e-14);
    }
}
