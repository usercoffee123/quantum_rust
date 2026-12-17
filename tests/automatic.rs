use qiskit_rust::program::Program;
use serde_json::{Value, json};

fn execute(request: Value) -> Value {
    let program: Program = serde_json::from_value(request).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

fn sampling_request() -> Value {
    json!({
        "schema_version": 1,
        "method": "automatic",
        "num_qubits": 2,
        "num_clbits": 2,
        "shots": 16,
        "memory": true,
        "seed": 7,
        "instructions": [
            {"op":"gate","gate":{"gate":"x","target":0}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":1}},
            {"op":"measure","qubit":1,"bit":0},
            {"op":"measure","qubit":0,"bit":1}
        ]
    })
}

#[test]
fn selects_and_reports_stabilizer_for_wide_sampling() {
    let mut request = sampling_request();
    request["num_qubits"] = json!(70);
    request["instructions"][1]["gate"]["target"] = json!(69);
    request["instructions"][2]["qubit"] = json!(69);
    let automatic = execute(request.clone());
    assert_eq!(automatic["selected_method"], "stabilizer");
    assert_eq!(automatic["execution_mode"], "stabilizer");
    assert_eq!(automatic["counts"], json!({"11":16}));
    assert_eq!(automatic["memory"], json!(vec!["11"; 16]));

    request["method"] = json!("stabilizer");
    let explicit = execute(request);
    assert!(explicit.get("selected_method").is_none());
    assert_eq!(automatic["memory"], explicit["memory"]);
    assert_eq!(automatic["state_bytes"], explicit["state_bytes"]);
}

#[test]
fn checks_both_conditional_branches_and_supports_pauli_noise() {
    let request = json!({
        "schema_version": 1, "method": "automatic", "num_qubits": 1, "num_clbits": 1, "shots": 16,
        "instructions": [
            {"op":"channel","channel":{"kind":"pauli","target":0,"x":1.0}},
            {"op":"measure","qubit":0,"bit":0},
            {"op":"if_else","mask":1,"value":1,"then_instructions":[{"op":"reset","qubit":0}],
             "else_instructions":[{"op":"gate","gate":{"gate":"x","target":0}}]},
            {"op":"measure","qubit":0,"bit":0}
        ]
    });
    let automatic = execute(request.clone());
    assert_eq!(automatic["selected_method"], "stabilizer");
    assert_eq!(automatic["counts"], json!({"0":16}));

    let mut non_clifford_branch = request.clone();
    non_clifford_branch["instructions"][2]["else_instructions"][0]["gate"]["gate"] = json!("t");
    let automatic = execute(non_clifford_branch);
    assert_eq!(automatic["selected_method"], "statevector");
    assert_eq!(automatic["counts"], json!({"0":16}));

    let mut invalid_branch = request;
    invalid_branch["instructions"][2]["else_instructions"][0]["gate"]["target"] = json!(2);
    let program: Program = serde_json::from_value(invalid_branch).unwrap();
    assert!(program.run().is_err());
}

#[test]
fn preserves_dense_results_features_and_compaction() {
    let mut request = sampling_request();
    request["results"] = json!([{"label":"full","query":{"kind":"statevector"}}]);
    let automatic = execute(request.clone());
    assert_eq!(automatic["selected_method"], "statevector");
    assert_eq!(automatic["results"]["full"][3], json!([1.0, 0.0]));

    request.as_object_mut().unwrap().remove("results");
    request["shot_branching"] = json!(true);
    assert_eq!(execute(request.clone())["selected_method"], "statevector");

    request.as_object_mut().unwrap().remove("shot_branching");
    request["num_qubits"] = json!(18);
    request["memory_limit_bytes"] = json!(64);
    let automatic = execute(request.clone());
    assert_eq!(automatic["selected_method"], "statevector");
    assert_eq!(automatic["num_qubits"], 18);
    assert_eq!(automatic["state_bytes"], 64);
    assert_eq!(automatic["counts"], json!({"11":16}));

    request.as_object_mut().unwrap().remove("method");
    let default_method = execute(request);
    assert!(default_method.get("selected_method").is_none());
    assert_eq!(default_method["memory"], automatic["memory"]);
}

#[test]
fn chooses_mps_for_a_wide_line_with_sufficient_workspace() {
    let mut instructions = vec![json!({"op":"gate","gate":{"gate":"ry","target":0,"theta":0.5}})];
    for target in 1..28 {
        instructions
            .push(json!({"op":"gate","gate":{"gate":"cx","control":target-1,"target":target}}));
    }
    for target in 0..28 {
        instructions.push(json!({"op":"measure","qubit":target,"bit":target}));
    }
    let mut request = json!({
        "schema_version": 1, "method": "automatic", "num_qubits": 28,
        "num_clbits": 28, "shots": 64, "memory": true, "seed": 42,
        "instructions": instructions
    });
    let automatic = execute(request.clone());
    assert_eq!(automatic["selected_method"], "matrix_product_state");
    assert_eq!(automatic["max_bond_dimension"], 2);

    request["method"] = json!("matrix_product_state");
    assert_eq!(execute(request.clone())["memory"], automatic["memory"]);

    request["method"] = json!("automatic");
    request["workspace_limit_bytes"] = 128.into();
    let invalid_dense: Program = serde_json::from_value(request).unwrap();
    assert!(
        invalid_dense
            .run()
            .unwrap_err()
            .to_string()
            .contains("state exceeds memory limit")
    );
}

#[test]
fn chooses_routed_mps_when_a_terminal_circuit_cannot_fit_dense() {
    for (width, budget) in [(25, 1 << 20), (12, 4 << 10)] {
        let mut instructions = vec![
            json!({"op":"gate","gate":{"gate":"ry","target":0,"theta":0.37}}),
            json!({"op":"gate","gate":{"gate":"cx","control":0,"target":width - 1}}),
        ];
        for qubit in 0..width {
            instructions.push(json!({"op":"measure","qubit":qubit,"bit":qubit}));
        }
        let mut request = json!({
            "schema_version": 1, "method": "automatic", "num_qubits": width,
            "num_clbits": width, "shots": 64, "memory": true, "seed": 42,
            "memory_limit_bytes": budget, "instructions": instructions
        });
        let automatic = execute(request.clone());
        assert_eq!(automatic["selected_method"], "matrix_product_state");
        assert_eq!(automatic["max_bond_dimension"], 2);
        assert!(automatic["state_bytes"].as_u64().unwrap() < budget);

        request["method"] = json!("matrix_product_state");
        assert_eq!(execute(request)["memory"], automatic["memory"]);
    }
}

#[test]
fn chooses_shot_branching_for_shared_feedback_and_uses_budgeted_trajectory_fallback() {
    let mut request = json!({
        "schema_version":1, "method":"automatic", "num_qubits":14, "num_clbits":2,
        "shots":64, "memory":true, "seed":49,
        "instructions":[
            {"op":"gate","gate":{"gate":"ry","target":0,"theta":1.6}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":13}},
            {"op":"measure","qubit":0,"bit":0},
            {"op":"if_else","mask":1,"value":1,"then_instructions":[
                {"op":"gate","gate":{"gate":"x","target":13}}
            ]},
            {"op":"measure","qubit":13,"bit":1}
        ]
    });
    let branched = execute(request.clone());
    assert_eq!(branched["selected_method"], "statevector");
    assert_eq!(branched["execution_mode"], "shot_branching");

    request["memory_limit_bytes"] = (16 << 14).into();
    let trajectory = execute(request);
    assert_eq!(trajectory["execution_mode"], "trajectory");
    assert_eq!(trajectory["memory"], branched["memory"]);
    assert_eq!(trajectory["counts"], branched["counts"]);
}
