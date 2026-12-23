use qiskit_rust::program::Program;
use serde_json::{Value, json};

fn execute(request: Value) -> Value {
    let program: Program = serde_json::from_value(request).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

#[test]
fn statevector_reports_weighted_and_positioned_expectations() {
    let request = json!({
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
    let result = execute(request);
    for (value, expected) in [
        (&result["snapshots"]["before"], 1.),
        (&result["results"]["exact"], 1.),
        (&result["estimates"]["after"]["mean"], 1.),
        (&result["estimates"]["weighted"]["mean"], 0.8),
    ] {
        assert!((value.as_f64().unwrap() - expected).abs() < 1e-14);
    }
}
