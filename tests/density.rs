use num_complex::Complex64;
use qiskit_rust::program::{Program, ResultValue};
use serde_json::json;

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
