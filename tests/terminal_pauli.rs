use qiskit_rust::program::Program;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn execute(value: Value) -> Value {
    let program: Program = serde_json::from_value(value).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

fn gate(gate: &str, target: usize) -> Value {
    json!({"op":"gate","gate":{"gate":gate,"target":target}})
}

fn measure(qubit: usize, bit: usize) -> Value {
    json!({"op":"measure","qubit":qubit,"bit":bit})
}

fn channel(channel: Value) -> Value {
    json!({"op":"channel","channel":channel})
}

fn bell_request() -> Value {
    let mut instructions = vec![
        gate("h", 0),
        json!({"op":"gate","gate":{"gate":"cx","control":0,"target":9}}),
        channel(json!({"kind":"pauli","target":0,"x":0.125,"y":0.125,"z":0.25})),
    ];
    instructions.extend((0..10).map(|q| measure(q, q)));
    instructions.extend([measure(0, 10), measure(9, 11), measure(0, 9)]);
    json!({"schema_version":1,"num_qubits":10,"num_clbits":12,
        "shots":257,"seed":26,"memory":true,"terminal_pauli_sampling":true,
        "instructions":instructions,"parallel_threshold":0,"memory_limit_bytes":16384,
        "readout_errors":[{"qubit":9,"p_1_given_0":1.0,"p_0_given_1":1.0}]})
}

#[test]
fn compact_and_streamed_pauli_sampling_preserve_correlations_and_shot_order() {
    let mut request = bell_request();
    let baseline = execute(request.clone());
    assert_eq!(baseline["execution_mode"], "terminal_pauli_sampling");
    assert!(baseline.get("trajectory").is_none());
    let memory = baseline["memory"].as_array().unwrap();
    assert_eq!(memory.len(), 257);
    let mut counts = BTreeMap::new();
    let mut odd = 0;
    for sample in memory {
        let bits = sample.as_str().unwrap();
        let word = u16::from_str_radix(bits, 2).unwrap();
        *counts.entry(bits).or_insert(0) += 1;
        let bit0 = word & 1;
        assert_eq!((word >> 9) & 1, bit0); // Overwrites the earlier readout of qubit 9.
        assert_eq!((word >> 10) & 1, bit0); // Repeated readout of qubit 0.
        assert_eq!(word & 0b0001_1111_1110, 0);
        let before_readout = 1 ^ (word >> 11);
        odd += usize::from(bit0 != before_readout);
    }
    assert_eq!(baseline["counts"], json!(counts));
    assert!((odd as f64 / 257.0 - 0.25).abs() < 0.10);

    request["threads"] = json!(4);
    assert_eq!(execute(request.clone())["memory"], baseline["memory"]);
    request["precision"] = json!("f32");
    let compact = execute(request.clone());
    assert_eq!(compact["memory"], baseline["memory"]);
    // 257 threshold/index pairs fit but 1024 bins do not.
    request["workspace_limit_bytes"] = json!(5120);
    let streamed = execute(request.clone());
    assert_eq!(streamed["execution_mode"], "terminal_pauli_sampling");
    assert_eq!(streamed["counts"], baseline["counts"]);
    assert_eq!(streamed["memory"], baseline["memory"]);

    request["memory"] = json!(false);
    let counts_only = execute(request);
    assert_eq!(counts_only["counts"], baseline["counts"]);
    assert!(counts_only.get("memory").is_none());
}

#[test]
fn full_register_pauli_sampling_preserves_seeded_classical_words() {
    let mut request = json!({
        "schema_version":1,"num_qubits":3,"num_clbits":66,
        "shots":129,"seed":31,"memory":true,"terminal_pauli_sampling":true,
        "instructions":[
            gate("h", 0),
            channel(json!({"kind":"pauli","target":1,"x":1.0})),
            measure(2,2),measure(1,1),measure(0,0),measure(1,1)
        ]
    });
    let packed = execute(request.clone());
    assert_eq!(packed["execution_mode"], "terminal_pauli_sampling");
    request["readout_errors"] = json!([{"qubit":0,"p_1_given_0":0.0,"p_0_given_1":0.0}]);
    let mapped = execute(request);
    assert_eq!(packed["memory"], mapped["memory"]);
    assert_eq!(packed["counts"], mapped["counts"]);
    for shot in packed["memory"].as_array().unwrap() {
        let bits = shot.as_str().unwrap();
        assert_eq!(bits.len(), 66);
        assert!(bits[..64].bytes().all(|bit| bit == b'0'));
        assert_eq!(bits.as_bytes()[64], b'1');
    }
}

#[test]
fn basis_pauli_sampling_draws_each_noise_event_before_readout() {
    let mut request = json!({"schema_version":1,"num_qubits":3,"num_clbits":3,
    "shots":128,"seed":31,"memory":true,"terminal_pauli_sampling":true,
    "initial_state":{"kind":"basis","index":4},"global_phase":0.37,
    "readout_errors":[{"qubit":0,"p_1_given_0":0.18,"p_0_given_1":0.32}],
    "instructions":[
        channel(json!({"kind":"pauli","target":0,"z":0.75})),
        channel(json!({"kind":"pauli","target":1,"y":0.5})),
        channel(json!({"kind":"pauli","target":1,"x":0.25,"y":0.5})),
        channel(json!({"kind":"pauli_pair","targets":[2,0],"terms":[
            {"pauli":"II","probability":0.125},{"pauli":"YX","probability":0.875}
        ]})),
        measure(0,0),measure(1,1),measure(0,2)
    ]});
    let fast = execute(request.clone());
    assert_eq!(fast["execution_mode"], "terminal_pauli_sampling");
    request
        .as_object_mut()
        .unwrap()
        .remove("terminal_pauli_sampling");
    let legacy = execute(request);
    assert_eq!(legacy["execution_mode"], "trajectory");
    // A basis input samples deterministically given the noise and readout draws,
    // so both sampling orders must produce the same exact shot sequence here.
    assert_eq!(fast["memory"], legacy["memory"]);
    assert_eq!(fast["counts"], legacy["counts"]);
}

#[test]
fn pauli_sampling_falls_back_when_trajectory_state_or_workspace_is_needed() {
    let request = bell_request();
    let mut tight = request.clone();
    tight["workspace_limit_bytes"] = json!(0);
    let fallback = execute(tight.clone());
    assert_eq!(fallback["execution_mode"], "trajectory");
    tight["terminal_pauli_sampling"] = json!(false);
    assert_eq!(fallback["memory"], execute(tight)["memory"]);

    let mut estimate = request.clone();
    estimate["estimates"] = json!([{"label":"Z0","terms":[{"pauli":"IIIIIIIIIZ"}]}]);
    let out = execute(estimate);
    assert_eq!(out["execution_mode"], "trajectory");
    assert_eq!(out["estimates"]["Z0"]["samples"], 257);

    for instruction in [
        gate("x", 1),
        measure(0, 0),
        channel(json!({"kind":"amplitude_damping","target":0,"gamma":0.1})),
    ] {
        let mut interleaved = request.clone();
        interleaved["instructions"]
            .as_array_mut()
            .unwrap()
            .insert(3, instruction);
        // A measurement after all channels belongs to the terminal suffix;
        // put it ahead of a channel to test an actual mid-circuit write.
        if interleaved["instructions"][3]["op"] == "measure" {
            interleaved["instructions"]
                .as_array_mut()
                .unwrap()
                .swap(2, 3);
        }
        assert_eq!(execute(interleaved)["execution_mode"], "trajectory");
    }

    let mut snapshot = request;
    snapshot["shots"] = json!(1);
    snapshot["instructions"].as_array_mut().unwrap().insert(
        3,
        json!({"op":"save","label":"norm","query":{"kind":"norm_squared"}}),
    );
    snapshot["results"] = json!([{"label":"state","query":{"kind":"probabilities","qubits":[0]}}]);
    let out = execute(snapshot);
    assert_eq!(out["execution_mode"], "trajectory");
    assert!((out["snapshots"]["norm"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!(out["results"]["state"].is_array());
}
