use qiskit_rust::program::Program;
use serde_json::{Value, json};

fn measure_pair(terms: Value) -> Value {
    json!({
        "schema_version": 1, "num_qubits": 2, "num_clbits": 2,
        "shots": 8192, "seed": 41, "memory": true,
        "instructions": [
            {"op": "channel", "channel": {"kind": "pauli_pair", "targets": [0, 1], "terms": terms}},
            {"op": "measure", "qubit": 0, "bit": 0},
            {"op": "measure", "qubit": 1, "bit": 1}
        ]
    })
}

fn run(request: Value) -> Value {
    let program: Program = serde_json::from_value(request).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

#[test]
fn a_joint_draw_never_decorrelates_two_bit_flips() {
    let mut request = measure_pair(json!([
        {"pauli": "II", "probability": 0.75}, {"pauli": "XX", "probability": 0.25}
    ]));
    // An estimate requires trajectories even when terminal noise can be sampled in bulk.
    request["estimates"] = json!([{"label": "parity", "terms": [{"pauli": "ZZ"}]}]);
    let serial = run(request.clone());
    let count = serial["counts"].as_object().unwrap();
    assert_eq!(count.len(), 2);
    assert_eq!(
        count["00"].as_u64().unwrap() + count["11"].as_u64().unwrap(),
        8192
    );
    assert!((count["11"].as_f64().unwrap() / 8192. - 0.25).abs() < 0.025);
    assert_eq!(serial["estimates"]["parity"]["mean"], 1.);

    request["threads"] = json!(4);
    request["trajectory_parallelism"] = json!("shots");
    let parallel = run(request);
    assert_eq!(parallel["trajectory"]["shot_workers"], 4);
    assert_eq!(parallel["memory"], serial["memory"]);
    assert_eq!(parallel["estimates"], serial["estimates"]);
}

#[test]
fn the_rightmost_pauli_uses_the_first_ordered_target() {
    let output = run(json!({
        "schema_version": 1, "num_qubits": 3, "shots": 1,
        "initial_state": {"kind": "basis", "index": 4},
        "instructions": [{"op": "channel", "channel": {
            "kind": "pauli_pair", "targets": [2, 0], "terms": [
                {"pauli": "XY", "probability": 1.}, {"pauli": "ZI", "probability": 0.}
            ]
        }}],
        "results": [{"label": "probes", "query": {"kind": "amplitudes", "indices": [0, 1]}}]
    }));
    // X on q0 and Y on q2 take |100> to -i|001>. Swapping the labels' operands gives +i.
    assert_eq!(output["results"]["probes"], json!([[0., 0.], [0., -1.]]));
}

#[test]
fn depolarization_gives_the_expected_four_outcomes() {
    let lambda = 0.24;
    let terms = (*b"IXYZ")
        .into_iter()
        .flat_map(|a| b"IXYZ".map(|b| (a, b)))
        .map(|(a, b)| {
            json!({"pauli": format!("{}{}", char::from(a), char::from(b)),
                "probability": lambda / 16. + if (a, b) == (b'I', b'I') { 1. - lambda } else { 0. }})
        })
        .collect::<Vec<_>>();
    let output = run(measure_pair(json!(terms)));
    let counts = output["counts"].as_object().unwrap();
    for (word, expected) in [("00", 0.82), ("01", 0.06), ("10", 0.06), ("11", 0.06)] {
        assert!((counts[word].as_f64().unwrap() / 8192. - expected).abs() < 0.016);
    }
}

#[test]
fn joint_distribution_and_targets_are_validated() {
    for (targets, terms, message) in [
        (
            json!([0, 0]),
            json!([{"pauli": "II", "probability": 1.}]),
            "distinct qubits",
        ),
        (
            json!([2, 1]),
            json!([{"pauli": "II", "probability": 1.}]),
            "distinct qubits",
        ),
        (json!([0, 1]), json!([]), "one to sixteen"),
        (
            json!([0, 1]),
            json!([{"pauli": "X", "probability": 1.}]),
            "exactly two",
        ),
        (
            json!([0, 1]),
            json!([{"pauli": "XA", "probability": 1.}]),
            "exactly two",
        ),
        (
            json!([0, 1]),
            json!([{"pauli": "IX", "probability": -0.2}]),
            "finite and in",
        ),
        (
            json!([0, 1]),
            json!([{"pauli": "XX", "probability": 0.9}]),
            "sum to one",
        ),
        (
            json!([0, 1]),
            json!([{"pauli": "XX", "probability": 0.5}, {"pauli": "XX", "probability": 0.5}]),
            "duplicate",
        ),
    ] {
        let mut request = measure_pair(terms);
        request["instructions"][0]["channel"]["targets"] = targets;
        let program: Program = serde_json::from_value(request).unwrap();
        let error = program.run().unwrap_err().to_string();
        assert!(
            error.contains(message),
            "{error:?} did not contain {message:?}"
        );
    }
}
