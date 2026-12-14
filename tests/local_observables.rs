use qiskit_rust::program::Program;
use serde_json::{Value, json};

fn execute(request: Value) -> Value {
    let program: Program = serde_json::from_value(request).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

#[test]
fn packed_tableau_and_routed_mps_match_dense_weighted_expectations() {
    let mut request = json!({
        "schema_version": 1, "num_qubits": 5, "shots": 13,
        "instructions": [
            {"op":"gate","gate":{"gate":"h","target":0}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":4}},
            {"op":"save","label":"before","query":{"kind":"expectation","terms":[{"pauli":"XIIIX"}]}},
            {"op":"gate","gate":{"gate":"s","target":4}},
            {"op":"save_estimate","label":"after","terms":[{"pauli":"YIIIX"}]}
        ],
        "estimates":[{"label":"weighted","terms":[
            {"pauli":"YIIIX","weight":0.6}, {"pauli":"ZIIIZ","weight":0.2},
            {"pauli":"YIIII","weight":0.9}
        ]}],
        "results":[{"label":"exact","query":{"kind":"expectation","terms":[{"pauli":"YIIIX"}]}}]
    });
    let dense = execute(request.clone());
    assert!((dense["estimates"]["weighted"]["mean"].as_f64().unwrap() - 0.8).abs() < 1e-14);
    for method in ["stabilizer", "matrix_product_state"] {
        request["method"] = json!(method);
        let result = execute(request.clone());
        for (group, field, component) in [
            ("snapshots", "before", None),
            ("results", "exact", None),
            ("estimates", "after", Some("mean")),
            ("estimates", "weighted", Some("mean")),
        ] {
            let value = |result: &Value| {
                let field = &result[group][field];
                component.map_or(field, |key| &field[key]).as_f64().unwrap()
            };
            assert!(
                (value(&result) - value(&dense)).abs() < 1e-14,
                "{method}, {field}"
            );
        }
    }
}

#[test]
fn wide_stabilizer_and_mps_observe_paulis_across_word_boundaries() {
    let label = format!("Z{}Z", "I".repeat(68));
    let mut request = json!({
        "schema_version": 1, "num_qubits": 70,
        "instructions": [
            {"op":"gate","gate":{"gate":"h","target":0}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":69}}
        ],
        "results":[{"label":"exact","query":{"kind":"expectation","terms":[{"pauli":label}]}}]
    });
    for method in ["stabilizer", "matrix_product_state"] {
        request["method"] = json!(method);
        let result = execute(request.clone());
        assert!((result["results"]["exact"].as_f64().unwrap() - 1.).abs() < 1e-14);
        assert!(result.get("counts").is_none());
    }
}

#[test]
fn local_noisy_trajectory_estimates_precede_the_terminal_sampling() {
    for method in ["stabilizer", "matrix_product_state"] {
        let request = json!({
            "schema_version":1, "num_qubits":1, "num_clbits":1, "shots":129, "seed":71,
            "method":method, "memory":true,
            "instructions":[
                {"op":"gate","gate":{"gate":"h","target":0}},
                {"op":"channel","channel":{"kind":"pauli","target":0,"z":0.5}},
                {"op":"save_estimate","label":"x","terms":[{"pauli":"X"}]},
                {"op":"measure","qubit":0,"bit":0}
            ],
            "estimates":[{"label":"x_final","terms":[{"pauli":"X"}]}]
        });
        let result = execute(request);
        let intermediate = &result["estimates"]["x"];
        assert_eq!(intermediate, &result["estimates"]["x_final"]);
        assert!(intermediate["mean"].as_f64().unwrap().abs() < 0.3);
        assert!(intermediate["standard_error"].as_f64().unwrap() > 0.01);
        assert_eq!(intermediate["samples"], 129);
    }
}
