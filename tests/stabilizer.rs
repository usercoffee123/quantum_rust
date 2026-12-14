use qiskit_rust::{Gate, stabilizer::StabilizerState};

#[test]
fn measures_entanglement_across_packed_words_and_supports_feedback() {
    let mut state = StabilizerState::new(130).unwrap();
    for outcome in [false, true] {
        state.reset();
        state.apply(&Gate::H { target: 63 }).unwrap();
        state
            .apply(&Gate::Cx {
                control: 63,
                target: 64,
            })
            .unwrap();
        state
            .apply(&Gate::Cx {
                control: 64,
                target: 129,
            })
            .unwrap();
        let bit = state.measure_z(64, || outcome).unwrap();
        assert_eq!(bit, outcome);
        assert_eq!(state.measure_z(63, || unreachable!()).unwrap(), bit);
        if bit {
            state.apply(&Gate::X { target: 129 }).unwrap();
        }
        assert!(!state.measure_z(129, || unreachable!()).unwrap());
        state.reset_qubit(63, || unreachable!()).unwrap();
        assert!(!state.measure_z(63, || unreachable!()).unwrap());
    }
}

#[test]
fn saved_repetition_circuit_has_expected_syndrome() {
    let distance = 21;
    let mut state = StabilizerState::new(2 * distance - 1).unwrap();
    assert_eq!(state.state_bytes(), 1992);
    for _ in 0..128 {
        state.reset();
        state
            .apply(&Gate::X {
                target: distance / 2,
            })
            .unwrap();
        for _ in 0..6 {
            for i in 0..distance - 1 {
                for control in [i, i + 1] {
                    state
                        .apply(&Gate::Cx {
                            control,
                            target: distance + i,
                        })
                        .unwrap();
                }
            }
            let mut syndrome = 0;
            for i in 0..distance - 1 {
                let value = state.measure_z(distance + i, || unreachable!()).unwrap();
                syndrome |= u64::from(value) << i;
            }
            assert_eq!(syndrome, 3 << (distance / 2 - 1));
            for i in 0..distance - 1 {
                state.reset_qubit(distance + i, || unreachable!()).unwrap();
            }
        }
    }
}

#[test]
fn invalid_operations_leave_state_untouched() {
    let mut state = StabilizerState::new(1).unwrap();
    assert!(StabilizerState::with_memory_limit(1, state.state_bytes() - 1).is_err());
    assert!(StabilizerState::new(usize::MAX).is_err());
    assert!(state.apply(&Gate::T { target: 0 }).is_err());
    assert!(state.apply(&Gate::S { target: 1 }).is_err());
    assert!(
        state
            .apply(&Gate::Cx {
                control: 0,
                target: 0,
            })
            .is_err()
    );
    assert!(state.measure_z(1, || unreachable!()).is_err());
    assert!(!state.measure_z(0, || unreachable!()).unwrap());
}

#[test]
fn prepared_terminal_tableau_preserves_seeded_measurement_and_readout_order() {
    use qiskit_rust::program::Program;
    use serde_json::json;

    let mut request = json!({
        "schema_version": 1,
        "method": "stabilizer",
        "num_qubits": 66,
        "num_clbits": 4,
        "shots": 257,
        "memory": true,
        "seed": 87,
        "readout_errors": [
            {"qubit": 0, "p_1_given_0": 0.21, "p_0_given_1": 0.13},
            {"qubit": 65, "p_1_given_0": 0.08, "p_0_given_1": 0.09}
        ],
        "instructions": [
            {"op": "gate", "gate": {"gate": "h", "target": 0}},
            {"op": "gate", "gate": {"gate": "cx", "control": 0, "target": 65}},
            {"op": "gate", "gate": {"gate": "x", "target": 65}},
            {"op": "gate", "gate": {"gate": "h", "target": 12}},
            {"op": "measure", "qubit": 0, "bit": 3},
            {"op": "measure", "qubit": 12, "bit": 2},
            {"op": "measure", "qubit": 65, "bit": 1},
            {"op": "measure", "qubit": 0, "bit": 0}
        ]
    });
    let prepared: Program = serde_json::from_value(request.clone()).unwrap();
    request["workspace_limit_bytes"] = 0.into();
    let fallback: Program = serde_json::from_value(request).unwrap();
    let a = serde_json::to_value(prepared.run().unwrap()).unwrap();
    let b = serde_json::to_value(fallback.run().unwrap()).unwrap();
    assert_eq!(a["memory"], b["memory"]);
    assert_eq!(a["counts"], b["counts"]);
}
