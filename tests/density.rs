use num_complex::Complex64;
use qiskit_rust::program::{Program, ResultValue};
use serde_json::json;

#[test]
fn pure_density_saves_trace_out_idle_and_entangled_qubits() {
    let value = json!({
        "schema_version": 1, "num_qubits": 12, "method": "automatic",
        "memory_limit_bytes": 1 << 20,
        "instructions": [
            {"op": "gate", "gate": {"gate":"h","target":0}},
            {"op": "gate", "gate": {"gate":"cx","control":0,"target":1}},
            {"op": "save", "label":"reduced", "query":{"kind":"density_matrix","qubits":[0]}}
        ],
        "results": [
            {"label":"amplitudes","query":{"kind":"amplitudes","indices":[0,1,2,3]}}
        ]
    });
    let program: Program = serde_json::from_value(value).unwrap();
    let output = serde_json::to_value(program.run().unwrap()).unwrap();
    assert_eq!(output["selected_method"], "statevector");
    assert_eq!(output["state_bytes"], 16 << 12);
    let half = 2_f64.sqrt().recip();
    assert!((output["results"]["amplitudes"][3][0].as_f64().unwrap() - half).abs() < 1e-14);
    let rho = &output["snapshots"]["reduced"];
    for i in 0..2 {
        for j in 0..2 {
            assert!((rho[i][j][0].as_f64().unwrap() - if i == j { 0.5 } else { 0. }).abs() < 1e-14);
            assert_eq!(rho[i][j][1], 0.);
        }
    }
}

#[test]
fn automatic_keeps_reset_density_exact_and_rejects_mixed_multishot_saves() {
    let mut value = json!({
        "schema_version": 1, "num_qubits": 2, "num_clbits": 1, "method": "automatic", "shots": 4,
        "instructions": [
            {"op": "gate", "gate": {"gate":"h","target":0}},
            {"op": "gate", "gate": {"gate":"cx","control":0,"target":1}},
            {"op": "reset", "qubit":0},
            {"op": "measure", "qubit":1, "bit":0}
        ],
        "results": [
            {"label":"density","query":{"kind":"density_matrix"}}
        ]
    });
    let program: Program = serde_json::from_value(value.clone()).unwrap();
    let output = serde_json::to_value(program.run().unwrap()).unwrap();
    assert_eq!(output["selected_method"], "density_matrix");
    let rho = &output["results"]["density"];
    let probabilities: Vec<_> = (0..4).map(|i| rho[i][i][0].as_f64().unwrap()).collect();
    for (actual, expected) in probabilities.into_iter().zip([0.5, 0., 0.5, 0.]) {
        assert!((actual - expected).abs() < 1e-14);
    }

    value["results"]
        .as_array_mut()
        .unwrap()
        .push(json!({"label":"amplitudes","query":{"kind":"statevector"}}));
    let program: Program = serde_json::from_value(value).unwrap();
    assert!(
        program
            .run()
            .unwrap_err()
            .to_string()
            .contains("dynamic multi-shot programs return counts or estimates")
    );
}

#[test]
fn exact_noisy_bell_and_permuted_reductions() {
    let request = json!({
        "schema_version": 1, "method": "density_matrix", "num_qubits": 3,
        "instructions": [
            {"op":"gate","gate":{"gate":"h","target":0}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":2}},
            {"op":"channel","channel":{"kind":"amplitude_damping","target":0,"gamma":0.36}}
        ],
        "results": [
            {"label":"density","query":{"kind":"density_matrix","qubits":[2,0]}},
            {"label":"q0","query":{"kind":"probabilities","qubits":[0]}},
            {"label":"yy","query":{"kind":"expectation","terms":[{"pauli":"YIY"}]}}
        ]
    });
    let program: Program = serde_json::from_value(request).unwrap();
    let result = program.run().unwrap();
    assert_eq!(result.state_bytes, 64 * size_of::<Complex64>());
    let ResultValue::DensityMatrix(matrix) = &result.results["density"] else {
        panic!("expected a density matrix");
    };
    let expected = [
        [0.5, 0., 0., 0.4],
        [0., 0.18, 0., 0.],
        [0., 0., 0., 0.],
        [0.4, 0., 0., 0.32],
    ];
    for (row, expected) in matrix.iter().zip(expected) {
        for (&[real, imag], expected) in row.iter().zip(expected) {
            assert!((real - expected).abs() < 1e-14);
            assert_eq!(imag, 0.);
        }
    }
    let ResultValue::Probabilities(q0) = &result.results["q0"] else {
        panic!("expected probabilities");
    };
    assert!((q0[0] - 0.68).abs() < 1e-14 && (q0[1] - 0.32).abs() < 1e-14);
    let ResultValue::Scalar(yy) = result.results["yy"] else {
        panic!("expected a scalar");
    };
    assert!((yy + 0.8).abs() < 1e-14);
}

#[test]
fn density_terminal_measurements_support_shot_memory_and_resource_limits() {
    let request = json!({
        "schema_version": 1, "method": "density_matrix", "num_qubits": 2, "num_clbits": 2,
        "shots": 7, "memory": true, "threads": 2, "parallel_threshold": 1,
        "instructions": [
            {"op":"gate","gate":{"gate":"h","target":0}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":1}},
            {"op":"reset","qubit":0}, {"op":"reset","qubit":1},
            {"op":"gate","gate":{"gate":"x","target":1}},
            {"op":"measure","qubit":0,"bit":1},{"op":"measure","qubit":1,"bit":0}
        ]
    });
    let mut program: Program = serde_json::from_value(request).unwrap();
    let result = program.run().unwrap();
    assert_eq!(result.counts.unwrap()["01"], 7);
    assert_eq!(result.memory.unwrap().words(), &[1; 7]);
    program.memory_limit_bytes = 255;
    assert!(
        program
            .run()
            .unwrap_err()
            .0
            .contains("exceeds memory limit")
    );
}
