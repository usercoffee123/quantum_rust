use qiskit_rust::program::Program;
use serde_json::{Value, json};

fn run(input: Value) -> Value {
    let program: Program = serde_json::from_value(input).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

fn same_shots(ordinary: &Value, branching: &Value) {
    for key in ["counts", "memory", "estimates"] {
        assert_eq!(ordinary[key], branching[key], "{key} differs");
    }
}

#[test]
fn branch_histories_preserve_seeded_readout_feedback_and_estimates() {
    let input = json!({
        "schema_version": 1, "num_qubits": 3, "num_clbits": 3,
        "shots": 257, "seed": 42, "memory": true,
        "readout_errors": [{"qubit": 0, "p_1_given_0": 0.17, "p_0_given_1": 0.23}],
        "estimates": [{"label": "end", "terms": [{"pauli": "XZI", "weight": 0.25}, {"pauli": "IZI"}]}],
        "instructions": [
            {"op":"gate","gate":{"gate":"ry","target":0,"theta":1.3}},
            {"op":"gate","gate":{"gate":"h","target":1}},
            {"op":"gate","gate":{"gate":"cx","control":0,"target":2}},
            {"op":"channel","channel":{"kind":"pauli","target":2,"x":0.125}},
            {"op":"measure","qubit":0,"bit":1},
            {"op":"save_estimate","label":"mid","terms":[{"pauli":"ZII"}]},
            {"op":"if_else","mask":2,"value":2,"then_phase":0.47,"else_phase":-0.2,
                "then_instructions":[
                    {"op":"reset","qubit":2},
                    {"op":"if_else","mask":1,"value":0,
                        "then_instructions":[{"op":"gate","gate":{"gate":"t","target":1}}]}
                ],
                "else_instructions":[{"op":"gate","gate":{"gate":"ry","target":1,"theta":0.38}}]
            },
            {"op":"channel","channel":{"kind":"phase_damping","target":1,"gamma":0.28}},
            {"op":"channel","channel":{"kind":"amplitude_damping","target":2,"gamma":0.25}},
            {"op":"channel","channel":{"kind":"kraus","targets":[1],"operators":[
                [[[1.,0.],[0.,0.]],[[0.,0.],[0.,0.]]],
                [[[0.,0.],[0.,0.]],[[0.,0.],[1.,0.]]]
            ]}},
            {"op":"initialize","targets":[0],"state":{"kind":"amplitudes","values":[[0.6,0.0],[0.0,0.8]]}},
            {"op":"channel","channel":{"kind":"pauli_pair","targets":[2,0],"terms":[
                {"pauli":"II","probability":0.8},{"pauli":"XX","probability":0.2}
            ]}},
            {"op":"gate","gate":{"gate":"rx","target":1,"theta":0.9}},
            {"op":"measure","qubit":2,"bit":2},
            {"op":"measure","qubit":1,"bit":1},
            {"op":"measure","qubit":0,"bit":0}
        ]
    });

    for precision in ["f64", "f32"] {
        let mut request = input.clone();
        request["precision"] = json!(precision);
        let ordinary = run(request.clone());
        request["shot_branching"] = json!(true);
        request["threads"] = json!(4);
        request["parallel_threshold"] = json!(0);
        let branching = run(request);
        assert_eq!(branching["execution_mode"], "shot_branching");
        assert!(branching["trajectory"]["branch_splits"].as_u64().unwrap() > 0);
        assert_eq!(branching["trajectory"]["replayed_shots"], 0);
        same_shots(&ordinary, &branching);
    }
}

#[test]
fn branch_frontier_and_workspace_limits_preserve_shot_results() {
    let mut request = json!({
        "schema_version":1,"num_qubits":3,"num_clbits":3,"shots":123,"seed":13,"memory":true,
        "memory_limit_bytes":256,
        "instructions":[
            {"op":"gate","gate":{"gate":"h","target":0}},
            {"op":"gate","gate":{"gate":"h","target":1}},
            {"op":"gate","gate":{"gate":"h","target":2}},
            {"op":"measure","qubit":0,"bit":0},
            {"op":"save_estimate","label":"after_measure","terms":[{"pauli":"IIZ"}]},
            {"op":"measure","qubit":1,"bit":1},
            {"op":"gate","gate":{"gate":"x","target":2}},
            {"op":"measure","qubit":2,"bit":2}
        ]
    });
    let reference = run(request.clone());
    request["shot_branching"] = json!(true);
    let limited = run(request.clone());
    assert_eq!(limited["trajectory"]["state_buffers"], 2);
    assert!(limited["trajectory"]["replayed_shots"].as_u64().unwrap() > 0);
    same_shots(&reference, &limited);

    request["workspace_limit_bytes"] = json!(0);
    let no_workspace = run(request.clone());
    assert_eq!(no_workspace["execution_mode"], "trajectory");
    same_shots(&reference, &no_workspace);

    request["workspace_limit_bytes"] = json!(1024);
    request["memory_limit_bytes"] = json!(128);
    let one_buffer = run(request);
    assert_eq!(one_buffer["execution_mode"], "trajectory");
    same_shots(&reference, &one_buffer);
}

#[test]
fn branch_mode_preserves_shot_order_across_batches() {
    let mut request = json!({
        "schema_version":1,"num_qubits":2,"num_clbits":1,"shots":4129,"seed":76,
        "precision":"f16","memory":true,
        "instructions":[
            {"op":"gate","gate":{"gate":"h","target":0}},
            {"op":"measure","qubit":0,"bit":0},
            {"op":"reset","qubit":0},
            {"op":"if","bit":0,"value":true,"then_gates":[{"gate":"x","target":1}]},
            {"op":"measure","qubit":1,"bit":0}
        ]
    });
    let reference = run(request.clone());
    request["shot_branching"] = json!(true);
    let branching = run(request);
    assert_eq!(branching["execution_mode"], "shot_branching");
    assert_eq!(branching["trajectory"]["branch_splits"], 2);
    same_shots(&reference, &branching);
}
