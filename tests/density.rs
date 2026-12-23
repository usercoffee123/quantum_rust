use qiskit_rust::program::Program;
use serde_json::json;

#[test]
fn pure_density_saves_trace_out_idle_and_entangled_qubits() {
    let value = json!({
        "schema_version": 1, "num_qubits": 12,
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
fn statevector_rejects_density_saves_from_multiple_trajectories() {
    let value = json!({
        "schema_version": 1, "num_qubits": 2, "num_clbits": 1, "shots": 4,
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
    let program: Program = serde_json::from_value(value).unwrap();
    assert!(
        program
            .run()
            .unwrap_err()
            .to_string()
            .contains("dynamic multi-shot programs return counts or estimates")
    );
}
