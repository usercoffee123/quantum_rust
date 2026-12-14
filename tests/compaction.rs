use qiskit_rust::program::Program;
use serde_json::{Value, json};

fn run(request: Value) -> Value {
    let program: Program = serde_json::from_value(request).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

#[test]
fn compact_terminal_program_preserves_seeded_counts_and_shot_order() {
    let fixture = |width, control, target, basis| {
        json!({
            "schema_version": 1,
            "num_qubits": width,
            "num_clbits": 3,
            "shots": 256,
            "memory": true,
            "seed": 42,
            "initial_state": {"kind":"basis", "index":basis},
            "memory_limit_bytes": 64,
            "readout_errors": [{"qubit":target, "p_1_given_0":0.0, "p_0_given_1":0.2}],
            "instructions": [
                {"op":"gate", "gate":{"gate":"h", "target":control}},
                {"op":"gate", "gate":{"gate":"cx", "control":control, "target":target}},
                {"op":"measure", "qubit":target, "bit":2},
                {"op":"measure", "qubit":control, "bit":0}
            ]
        })
    };
    let compact = run(fixture(25, 23, 4, (1 << 4) | (1 << 12)));
    let explicit = run(fixture(2, 1, 0, 1));
    assert_eq!(compact["num_qubits"], 25);
    assert_eq!(compact["state_bytes"], 64);
    assert_eq!(compact["counts"], explicit["counts"]);
    assert_eq!(compact["memory"], explicit["memory"]);
}

#[test]
fn full_state_results_keep_declared_layout() {
    let result = run(json!({
        "schema_version": 1,
        "num_qubits": 4,
        "num_clbits": 1,
        "shots": 8,
        "instructions": [{"op":"measure", "qubit":3, "bit":0}],
        "results": [{"label":"state", "query":{"kind":"statevector"}}]
    }));
    assert_eq!(result["state_bytes"], 256);
    assert_eq!(result["results"]["state"].as_array().unwrap().len(), 16);
}

#[test]
fn unused_readout_rules_still_undergo_validation() {
    let program: Program = serde_json::from_value(json!({
        "schema_version": 1,
        "num_qubits": 8,
        "num_clbits": 1,
        "shots": 8,
        "instructions": [{"op":"measure", "qubit":7, "bit":0}],
        "readout_errors": [
            {"qubit":3, "p_1_given_0":0.0, "p_0_given_1":0.0},
            {"qubit":3, "p_1_given_0":0.1, "p_0_given_1":0.2}
        ]
    }))
    .unwrap();
    assert_eq!(
        program.run().unwrap_err().to_string(),
        "duplicate readout error for qubit",
    );
}

#[test]
fn compact_noisy_feedback_with_physical_wire_indices() {
    let request = |width, first, second| {
        json!({
            "schema_version": 1,
            "num_qubits": width,
            "num_clbits": 2,
            "shots": 256,
            "memory": true,
            "seed": 42,
            "memory_limit_bytes": 64,
            "readout_errors": [
                {"qubit":first, "p_1_given_0":0.1, "p_0_given_1":0.2}
            ],
            "instructions": [
                {"op":"gate", "gate":{"gate":"x", "target":first}},
                {"op":"channel", "channel":{"kind":"amplitude_damping", "target":first, "gamma":0.3}},
                {"op":"measure", "qubit":first, "bit":0},
                {"op":"if_else", "mask":1, "value":1, "then_instructions":[
                    {"op":"gate", "gate":{"gate":"x", "target":second}}
                ]},
                {"op":"measure", "qubit":second, "bit":1}
            ]
        })
    };
    let compact = run(request(127, 97, 121));
    let explicit = run(request(2, 0, 1));
    assert_eq!(compact["num_qubits"], 127);
    assert_eq!(compact["state_bytes"], 64);
    assert_eq!(compact["counts"], explicit["counts"]);
    assert_eq!(compact["memory"], explicit["memory"]);
}
