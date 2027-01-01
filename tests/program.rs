use qiskit_rust::{
    Complex64, Gate,
    program::{Instruction, PROGRAM_SCHEMA_VERSION, Program, Query, ResultRequest, ResultValue},
};
use serde_json::{Value, json};
use std::io::Write;
use std::process::{Command, Stdio};

fn execute(value: Value) -> Value {
    let program: Program = serde_json::from_value(value).unwrap();
    serde_json::to_value(program.run().unwrap()).unwrap()
}

fn reject(value: Value, message: &str) {
    let program: Program = serde_json::from_value(value).unwrap();
    let actual = program.run().unwrap_err().to_string();
    assert!(
        actual.contains(message),
        "{actual:?} did not contain {message:?}"
    );
}

fn gate(name: &str, target: usize) -> Value {
    json!({"op":"gate", "gate":{"gate":name, "target":target}})
}

fn cx(control: usize, target: usize) -> Value {
    json!({"op":"gate", "gate":{"gate":"cx", "control":control, "target":target}})
}

fn measure(qubit: usize, bit: usize) -> Value {
    json!({"op":"measure", "qubit":qubit, "bit":bit})
}

fn count(row: &Value, key: &str) -> u64 {
    row["counts"][key].as_u64().unwrap_or_default()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() < tolerance,
        "got {a}, expected {b} within {tolerance}"
    );
}

#[test]
fn constructs_and_executes_a_typed_program_without_json() {
    let mut program = Program::new(
        2,
        3,
        vec![
            Instruction::Gate {
                gate: Gate::X { target: 1 },
            },
            Instruction::Measure { qubit: 1, bit: 2 },
        ],
    );
    program.shots = Some(4);
    program.memory = true;
    program.results.push(ResultRequest {
        label: "probabilities".into(),
        query: Query::Probabilities { qubits: vec![1] },
    });
    let output = program.run().unwrap();
    assert_eq!(output.schema_version, PROGRAM_SCHEMA_VERSION);
    assert_eq!(output.counts.unwrap()["100"], 4);
    assert_eq!(output.memory.unwrap().words(), &[4; 4]);
    let ResultValue::Probabilities(probabilities) = &output.results["probabilities"] else {
        panic!("expected probabilities");
    };
    assert_eq!(probabilities, &[0., 1.]);

    program.num_clbits = 2;
    assert!(program.run().is_err());
}

#[test]
fn positioned_estimates_accumulate_at_each_save_point() {
    let mut request = json!({
        "schema_version":1, "num_qubits":2, "shots":64, "seed":23,
        "instructions":[gate("h",0), measure(0,0),
            {"op":"save_estimate","label":"before","terms":[{"pauli":"ZI"}]},
            gate("x",1),{"op":"save_estimate","label":"after","terms":[{"pauli":"ZI"}]}],
        "num_clbits":1
    });
    let serial = execute(request.clone());
    request["threads"] = json!(4);
    request["trajectory_parallelism"] = json!("shots");
    let parallel = execute(request);
    assert_eq!(serial["estimates"], parallel["estimates"]);
    assert_eq!(
        serial["estimates"]["before"],
        json!({"mean":1., "standard_error":0., "samples":64})
    );
    assert_eq!(serial["estimates"]["after"]["mean"], -1.);
}

#[test]
fn joint_assignment_preserves_correlations_with_compacted_wire_order() {
    let req = json!({
        "schema_version":1,"num_qubits":25,"num_clbits":3,"shots":64,"seed":7,"memory":true,
        "instructions":[gate("x",20), measure(20,2), measure(3,0)],
        "correlated_readout":[{"qubits":[20,3],"probabilities":[
            [1,0,0,0], [0,0,1,0], [0,0,1,0], [0,0,0,1]
        ]}]
    });
    let data = execute(req.clone());
    assert_eq!(data["state_bytes"], 64);
    assert_eq!(data["counts"], json!({"001":64}));
    assert_eq!(data["memory"][0], "001");
    let mut invalid = req;
    invalid["readout_errors"] = json!([{"qubit":20,"p_1_given_0":0.0,"p_0_given_1":0.0}]);
    reject(invalid, "exclusive");
}

#[test]
fn kraus_probability_and_ordered_targets_match_exact_channels() {
    let amplitude_damping = json!({
        "schema_version":1,"num_qubits":1,"shots":4096,"seed":7,
        "estimates":[{"label":"z","terms":[{"pauli":"Z"}]}],
        "instructions":[gate("x",0), {"op":"channel","channel":{
            "kind":"kraus","targets":[0],"operators":[
                [[[0.,0.],[0.,0.]],[[0.,0.],[0.,0.]]],
                [[[1.,0.],[0.,0.]],[[0.,0.],[0.75_f64.sqrt(),0.]]],
                [[[0.,0.],[0.5,0.]],[[0.,0.],[0.,0.]]]
            ]
        }}]
    });
    close(
        execute(amplitude_damping.clone())["estimates"]["z"]["mean"]
            .as_f64()
            .unwrap(),
        -0.5,
        0.05,
    );
    let mut invalid = amplitude_damping;
    invalid["instructions"][1]["channel"]["operators"][1][0][0] = json!([0., 0.]);
    reject(invalid, "trace preserving");

    let ordered = json!({
        "schema_version":1,"num_qubits":3,"num_clbits":2,"shots":8,
        "instructions":[gate("x",2),{"op":"channel","channel":{
            "kind":"kraus","targets":[2,0],"operators":[[
                [[1.,0.],[0.,0.],[0.,0.],[0.,0.]],
                [[0.,0.],[0.,0.],[0.,0.],[1.,0.]],
                [[0.,0.],[0.,0.],[1.,0.],[0.,0.]],
                [[0.,0.],[1.,0.],[0.,0.],[0.,0.]]
            ]]
        }},measure(2,0),measure(0,1)]
    });
    assert_eq!(execute(ordered)["counts"], json!({"11":8}));
}

#[test]
fn seeded_terminal_sampling_is_read_only_and_reproducible_across_threads() {
    let mut value = json!({
        "schema_version":1, "num_qubits":3, "num_clbits":3, "shots":4096, "seed":7,
        "parallel_threshold":0,
        "instructions":[gate("h",0),cx(0,1),cx(1,2),measure(2,0),measure(1,1),measure(0,2)],
        "results":[{"label":"state","query":{"kind":"amplitudes","indices":[0,1,7]}}]
    });
    let result = execute(value.clone());
    value["threads"] = json!(4);
    let threaded = execute(value);
    assert_eq!(result["execution_mode"], "terminal_sampling");
    assert_eq!(result["seed"], 7);
    assert_eq!(result["counts"], threaded["counts"]);
    assert_eq!(count(&result, "000") + count(&result, "111"), 4096);
    close(count(&result, "111") as f64 / 4096., 0.5, 0.035);
    for i in [0, 2] {
        close(
            result["results"]["state"][i][0].as_f64().unwrap(),
            2f64.sqrt().recip(),
            1e-14,
        );
    }
    assert_eq!(result["results"]["state"][1], json!([0., 0.]));
}

#[test]
fn streamed_sampling_uses_small_workspace_and_classical_writes_are_ordered() {
    let mut instructions = vec![gate("h", 0), cx(0, 12)];
    instructions.extend((0..13).map(|q| measure(q, 12 - q)));
    let mut value = json!({"schema_version":1, "num_qubits":13, "num_clbits":13,
        "instructions":instructions, "seed":19, "shots":512, "workspace_limit_bytes":8192});
    let streamed = execute(value.clone());
    assert_eq!(
        count(&streamed, "1000000000001") + count(&streamed, "0000000000000"),
        512
    );
    value["workspace_limit_bytes"] = json!(1 << 20);
    assert_eq!(execute(value.clone())["counts"], streamed["counts"]);
    value["workspace_limit_bytes"] = json!(64);
    reject(value, "thresholds exceed workspace");

    let mapped = execute(
        json!({"schema_version":1,"num_qubits":2,"num_clbits":3,"shots":9,
        "instructions":[gate("x",0),measure(0,1),measure(1,0),measure(1,2)]}),
    );
    assert_eq!(mapped["counts"], json!({"010":9}));
    let overwritten = execute(
        json!({"schema_version":1,"num_qubits":2,"num_clbits":3,"shots":9,
        "instructions":[gate("x",0),measure(0,1),measure(1,1)]}),
    );
    assert_eq!(overwritten["counts"], json!({"000":9}));
}

fn check_memory_histogram(output: &Value, shots: usize) {
    let memory = output["memory"].as_array().unwrap();
    assert_eq!(memory.len(), shots);
    let mut histogram = std::collections::BTreeMap::new();
    for word in memory {
        *histogram.entry(word.as_str().unwrap()).or_insert(0) += 1;
    }
    assert_eq!(output["counts"], json!(histogram));
}

#[test]
fn terminal_memory_scattered_from_sorted_thresholds_in_seeded_shot_order() {
    let mut instructions = vec![gate("h", 0), cx(0, 12), gate("x", 4)];
    instructions.extend((0..13).map(|q| measure(q, 12 - q)));
    instructions.push(measure(4, 7)); // Repeat a qubit and overwrite a classical bit.
    let mut request = json!({"schema_version":1,"num_qubits":13,"num_clbits":13,
        "shots":257,"seed":113,"memory":true,"instructions":instructions});
    let compact = execute(request.clone());
    request["workspace_limit_bytes"] = json!(8192);
    let streamed = execute(request.clone());
    check_memory_histogram(&streamed, 257);
    assert_eq!(streamed["memory"], compact["memory"]);
    let memory = streamed["memory"].as_array().unwrap();
    assert!(memory.windows(2).any(|w| w[0] != w[1]));
    assert!(
        memory
            .iter()
            .all(|x| x.as_str().unwrap().as_bytes()[5] == b'1')
    );
    request["memory"] = json!(false);
    let counts_only = execute(request);
    assert!(counts_only.get("memory").is_none());
    assert_eq!(counts_only["counts"], streamed["counts"]);
}

#[test]
fn shot_memory_checks_budget_before_allocation_and_requires_measurement() {
    let mut request = json!({"schema_version":1,"num_qubits":1,"num_clbits":64,
        "shots":3,"memory":true,"instructions":[gate("x",0),measure(0,63)]});
    let program: Program = serde_json::from_value(request.clone()).unwrap();
    let memory = program.run().unwrap().memory.unwrap();
    assert_eq!(memory.bit_width(), 64);
    assert_eq!(memory.words(), &[1 << 63; 3]);
    assert_eq!(
        execute(request.clone())["memory"][0],
        format!("1{}", "0".repeat(63))
    );
    request["result_limit_bytes"] = json!(8);
    reject(request.clone(), "result_limit_bytes");
    request["shots"] = json!(usize::MAX);
    reject(request.clone(), "shot memory exceeds result_limit_bytes");
    request["instructions"] = json!([gate("x", 0)]);
    reject(request, "shot memory requires at least one measurement");
}

#[test]
fn repeated_mid_circuit_measurement_entangled_reset_and_feedback() {
    let mut value = json!({
        "schema_version":1,"num_qubits":2,"num_clbits":5,"shots":1024,"seed":99,
        "parallel_threshold":0,
        "instructions":[gate("h",0),cx(0,1),measure(0,0),measure(0,3),
            {"op":"reset","qubit":0},measure(1,4),
            {"op":"if","bit":0,"value":true,"then_gates":[{"gate":"x","target":1}]},
            measure(0,1),measure(1,2)]});
    let result = execute(value.clone());
    value["threads"] = json!(4);
    assert_eq!(result["execution_mode"], "trajectory");
    assert_eq!(result["counts"], execute(value.clone())["counts"]);
    assert_eq!(count(&result, "00000") + count(&result, "11001"), 1024);
    assert!(count(&result, "11001") > 400);
    value["results"] = json!([{"label":"invalid","query":{"kind":"statevector"}}]);
    reject(value, "dynamic multi-shot programs return counts");
}

#[test]
fn readout_error_changes_classical_feedback_not_the_collapsed_state() {
    let result = execute(
        json!({"schema_version":1,"num_qubits":2,"num_clbits":2,"shots":1,
        "readout_errors":[{"qubit":0,"p_1_given_0":0.,"p_0_given_1":1.}],
        "instructions":[gate("x",0),measure(0,0),
          {"op":"if","bit":0,"value":false,"then_gates":[{"gate":"x","target":1}]},
          measure(1,1)],
        "results":[{"label":"state","query":{"kind":"statevector"}}]}),
    );
    assert_eq!(result["counts"], json!({"10":1}));
    assert_eq!(
        result["results"]["state"],
        json!([[0., 0.], [0., 0.], [0., 0.], [1., 0.]])
    );
}

#[test]
fn nested_branches_share_measurement_feedback_and_seed_across_workers() {
    let mut request = json!({
        "schema_version":1,"num_qubits":2,"num_clbits":4,"shots":513,"seed":27,
        "trajectory_parallelism":"shots",
        "instructions":[gate("h",0),measure(0,3),
            {"op":"if_else","mask":9,"value":8,"then_instructions":[
                {"op":"reset","qubit":0},
                {"op":"channel","channel":{"kind":"pauli","target":1,"x":1.}},
                measure(1,2),
                {"op":"if_else","mask":4,"value":4,"then_instructions":[measure(0,1)]}],
             "else_instructions":[gate("x",0),measure(0,0)]}]
    });
    let serial = execute(request.clone());
    request["threads"] = json!(4);
    let parallel = execute(request);
    assert_eq!(parallel["trajectory"]["shot_workers"], 4);
    assert_eq!(parallel["execution_mode"], "trajectory");
    assert_eq!(parallel["counts"], serial["counts"]);
    assert_eq!(count(&serial, "1100") + count(&serial, "0001"), 513);
    close(count(&serial, "1100") as f64 / 513., 0.5, 0.08);
}

#[test]
fn conditionals_validate_both_branches_and_can_use_classical_bit_63() {
    let mut request = json!({
        "schema_version":1,"num_qubits":1,"num_clbits":64,"shots":1,
        "instructions":[{"op":"if_else","mask":1u64 << 63,"value":1u64 << 63,
            "then_phase":0.5,"then_instructions":[measure(0,63)],
            "else_phase":0.75,"else_instructions":[gate("x",0)]}],
        "results":[{"label":"final","query":{"kind":"amplitudes","indices":[1]}}]
    });
    let output = execute(request.clone());
    assert_eq!(count(&output, &"0".repeat(64)), 1);
    let amplitude = &output["results"]["final"][0];
    close(amplitude[0].as_f64().unwrap(), 0.75_f64.cos(), 1e-14);
    close(amplitude[1].as_f64().unwrap(), 0.75_f64.sin(), 1e-14);

    request["num_clbits"] = json!(63);
    reject(request.clone(), "mask must select bits inside");
    request["num_clbits"] = json!(64);
    request["instructions"][0]["mask"] = json!(0);
    reject(request.clone(), "mask must select bits inside");
    request["instructions"][0]["mask"] = json!(1);
    reject(request.clone(), "value sets bits outside");
    request["instructions"][0]["value"] = json!(1);
    request["instructions"][0]["then_instructions"] = json!([measure(1, 63)]);
    reject(request.clone(), "qubit outside register");
    request["instructions"][0]["then_instructions"] =
        json!([{"op":"save","label":"branch","query":{"kind":"statevector"}}]);
    request["instructions"][0]["value"] = json!(0);
    request["instructions"][0]["then_phase"] = json!(0.0);
    let output = execute(request);
    assert_eq!(
        output["snapshots"]["branch"],
        json!([[1.0, 0.0], [0.0, 0.0]])
    );
}

#[test]
fn conditional_nesting_limit_applies_before_execution() {
    let wrap = |inner| json!({"op":"if_else","mask":1,"value":0,"then_instructions":[inner]});
    let mut branch = measure(0, 0);
    for _ in 0..32 {
        branch = wrap(branch);
    }
    let mut request = json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":2,
        "instructions":[branch]});
    assert_eq!(execute(request.clone())["counts"], json!({"0":2}));
    request["instructions"][0] = wrap(branch);
    reject(request, "conditional nesting exceeds 32 levels");
}

#[test]
fn noisy_tail_samples_correlated_bits_and_applies_ordered_independent_readouts() {
    let mut request = json!({"schema_version":1,"num_qubits":2,"num_clbits":5,
        "shots":8192,"seed":91,"parallel_threshold":0,"workspace_limit_bytes":0,
        "readout_errors":[{"qubit":1,"p_1_given_0":0.2,"p_0_given_1":0.2}],
        "instructions":[gate("h",0),cx(0,1),
            {"op":"channel","channel":{"kind":"pauli","target":0,"x":0.}},
            measure(1,2),measure(1,1),measure(1,4),measure(0,4),measure(0,0)]});
    let output = execute(request.clone());
    request["threads"] = json!(4);
    assert_eq!(output["counts"], execute(request)["counts"]);
    let mut both_flipped = 0;
    let mut one_flipped = 0;
    let mut ones = 0;
    let counts = output["counts"].as_object().unwrap();
    assert_eq!(
        counts.values().map(|v| v.as_u64().unwrap()).sum::<u64>(),
        8192
    );
    for (key, count) in counts {
        let [last, unused, first, second, truth] = key.as_bytes() else {
            unreachable!()
        };
        assert_eq!(last, truth, "last write should override the old readout");
        assert_eq!(*unused, b'0');
        let count = count.as_u64().unwrap();
        both_flipped += if first != truth && second != truth {
            count
        } else {
            0
        };
        one_flipped += if (first != truth) ^ (second != truth) {
            count
        } else {
            0
        };
        ones += if *truth == b'1' { count } else { 0 };
    }
    close(both_flipped as f64 / 8192., 0.04, 0.014);
    close(one_flipped as f64 / 8192., 0.32, 0.026);
    close(ones as f64 / 8192., 0.5, 0.028);
}

#[test]
fn estimates_precede_terminal_collapse_but_follow_mid_circuit_feedback() {
    let request = json!({"schema_version":1,"num_qubits":1,"num_clbits":2,
        "shots":1,"seed":27,
        "readout_errors":[{"qubit":0,"p_1_given_0":1.,"p_0_given_1":1.}],
        "instructions":[measure(0,0),{"op":"if","bit":0,"value":true,"then_gates":[
            {"gate":"h","target":0},{"gate":"s","target":0}]},measure(0,1)],
        "estimates":[{"label":"Y before readout","terms":[{"pauli":"Y"}]}],
        "results":[{"label":"Y after collapse","query":{"kind":"expectation","terms":[{"pauli":"Y"}]}},
                   {"label":"state","query":{"kind":"probabilities","qubits":[0]}}]});
    let output = execute(request);
    assert_eq!(
        output["estimates"]["Y before readout"],
        json!({"mean":1.,"samples":1,"standard_error":null})
    );
    assert_eq!(output["results"]["Y after collapse"], 0.);
    let probability = &output["results"]["state"];
    let word = output["counts"].as_object().unwrap().keys().next().unwrap();
    let actual_bit = usize::from(word.as_bytes()[0] == b'0');
    close(probability[actual_bit].as_f64().unwrap(), 1., 1e-14);
    assert_eq!(probability[1 - actual_bit], 0.);
}

#[test]
fn estimates_without_measurements_and_standard_error() {
    let mut request = json!({"schema_version":1,"num_qubits":1,"shots":4096,"seed":73,
        "parallel_threshold":0,"instructions":[gate("x",0),
            {"op":"channel","channel":{"kind":"amplitude_damping","target":0,"gamma":0.25}}],
        "estimates":[{"label":"weighted","terms":[{"pauli":"Z","weight":2.},{"pauli":"I"}]}]});
    let output = execute(request.clone());
    let estimate = &output["estimates"]["weighted"];
    assert!(output.get("counts").is_none());
    assert_eq!(estimate["samples"], 4096);
    let mean = estimate["mean"].as_f64().unwrap();
    close(mean, 0., 0.085);
    // The two possible trajectory expectations are -1 and 3.
    close(
        estimate["standard_error"].as_f64().unwrap(),
        ((3. - mean) * (mean + 1.) / 4095.).sqrt(),
        1e-14,
    );
    request["threads"] = json!(4);
    assert_eq!(output["estimates"], execute(request.clone())["estimates"]);

    request["instructions"] = json!([gate("x", 0)]);
    let ideal = execute(request.clone());
    assert_eq!(ideal["execution_mode"], "ideal");
    assert_eq!(
        ideal["estimates"]["weighted"],
        json!({"mean":-1.,"samples":4096,"standard_error":0.})
    );
    request["result_limit_bytes"] = json!(1);
    reject(request.clone(), "result_limit_bytes");
    request
        .as_object_mut()
        .unwrap()
        .remove("result_limit_bytes");
    request["results"] = json!([{"label":"weighted","query":{"kind":"norm_squared"}}]);
    reject(request.clone(), "unique");
    request["results"] = json!([]);
    request["estimates"][0]["terms"][0]["pauli"] = json!("XZ");
    reject(request.clone(), "Pauli terms");
    request.as_object_mut().unwrap().remove("shots");
    reject(request, "shots are required");
}

fn checkpoint_fixture() -> Value {
    json!({"schema_version":1,"num_qubits":6,"num_clbits":3,"seed":173,"shots":259,
        "global_phase":0.81,"initial_state":{"kind":"basis","index":32},
        "parallel_threshold":0, "readout_errors":[{"qubit":0,"p_1_given_0":0.1,"p_0_given_1":0.3}],
        "instructions":[gate("h",0),gate("h",2),gate("h",3),gate("h",4),cx(0,1),
            measure(0,0),{"op":"if","bit":0,"value":true,"then_gates":[{"gate":"x","target":1}],
                "else_gates":[{"gate":"h","target":1},{"gate":"s","target":1}],"else_phase":0.12},
            {"op":"reset","qubit":3},
            {"op":"channel","channel":{"kind":"amplitude_damping","target":2,"gamma":0.3}},
            measure(2,1),measure(1,2),measure(3,1)],
        "estimates":[{"label":"z2","terms":[{"pauli":"IIIZII"}]},
                     {"label":"y1","terms":[{"pauli":"IIIIYI","weight":-0.5}]}]})
}

#[test]
fn trajectory_shot_memory_preserves_parallel_order_and_readout() {
    let mut request = checkpoint_fixture();
    request["memory"] = json!(true);
    request["trajectory_checkpoint"] = json!(false);
    let serial = execute(request.clone());
    check_memory_histogram(&serial, 259);
    request["threads"] = json!(4);
    request["trajectory_checkpoint"] = json!(true);
    request["trajectory_parallelism"] = json!("shots");
    let parallel = execute(request);
    assert_eq!(parallel["trajectory"]["shot_workers"], 4);
    assert_eq!(serial["memory"], parallel["memory"]);
    assert_eq!(serial["counts"], parallel["counts"]);
    assert_eq!(serial["estimates"], parallel["estimates"]);
}

#[test]
fn checkpoint_and_parallel_batches_keep_seeded_counts_and_moments_in_order() {
    let mut request = checkpoint_fixture();
    for precision in ["f64", "f32"] {
        request["precision"] = json!(precision);
        request["threads"] = json!(1);
        request["trajectory_checkpoint"] = json!(false);
        request["trajectory_parallelism"] = json!("state");
        let original = execute(request.clone());
        assert_eq!(
            original["trajectory"],
            json!({"checkpoint":false,"shot_workers":1,"state_buffers":1})
        );
        assert!(
            original["estimates"]["z2"]["standard_error"]
                .as_f64()
                .unwrap()
                > 0.
        );
        request["trajectory_checkpoint"] = json!(true);
        assert_eq!(
            execute(request.clone())["trajectory"],
            json!({"checkpoint":true,"shot_workers":1,"state_buffers":2})
        );
        request["threads"] = json!(4);
        let auto_workers = if precision == "f64" { 4 } else { 1 };
        for (mode, workers) in [("state", 1), ("shots", 4), ("auto", auto_workers)] {
            request["trajectory_parallelism"] = json!(mode);
            let result = execute(request.clone());
            assert_eq!(
                result["trajectory"],
                json!({"checkpoint":true,"shot_workers":workers,"state_buffers":workers+1})
            );
            assert_eq!(result["counts"], original["counts"], "{mode} {precision}");
            assert_eq!(
                result["estimates"], original["estimates"],
                "{mode} {precision}"
            );
        }
    }
}

#[test]
fn trajectory_state_workspace_and_result_budgets_are_independent() {
    let mut request = checkpoint_fixture();
    request["threads"] = json!(4);
    request["trajectory_parallelism"] = json!("shots");
    const STATE: usize = 16 << 6;
    let full = execute(request.clone());
    for (memory, workspace, checkpoint, workers) in [
        (STATE, 32768, false, 1),
        (STATE * 2, 32768, true, 1),
        (STATE * 3, 32768, true, 2),
        (STATE * 5, 48, true, 2), // Two rows of a word and two Pauli expectations.
        (STATE * 5, 0, true, 1),
    ] {
        request["memory_limit_bytes"] = json!(memory);
        request["workspace_limit_bytes"] = json!(workspace);
        let limited = execute(request.clone());
        assert_eq!(
            limited["trajectory"],
            json!({"checkpoint":checkpoint,"shot_workers":workers,
            "state_buffers":workers+usize::from(checkpoint)})
        );
        assert_eq!(limited["counts"], full["counts"]);
        assert_eq!(limited["estimates"], full["estimates"]);
    }
    request["memory_limit_bytes"] = json!(STATE - 1);
    reject(request.clone(), "state exceeds memory limit");
    request["memory_limit_bytes"] = json!(5 * STATE);
    request["workspace_limit_bytes"] = json!(32768);
    request["result_limit_bytes"] = json!(300);
    reject(request, "result_limit_bytes");
}

#[test]
fn short_prefix_and_exact_single_shot_do_not_checkpoint() {
    let mut request = json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":32,
        "threads":4,"instructions":[gate("h",0),{"op":"reset","qubit":0},measure(0,0)]});
    assert_eq!(execute(request.clone())["trajectory"]["shot_workers"], 1);
    request["trajectory_parallelism"] = json!("shots");
    let result = execute(request.clone());
    assert_eq!(
        result["trajectory"],
        json!({"checkpoint":false,"shot_workers":4,"state_buffers":4})
    );
    request["shots"] = json!(1);
    request["instructions"] = json!([gate("h",0),gate("z",0),gate("z",0),gate("z",0),
        {"op":"reset","qubit":0},measure(0,0)]);
    request["results"] = json!([{"label":"state","query":{"kind":"probabilities","qubits":[0]}}]);
    let result = execute(request);
    assert_eq!(
        result["trajectory"],
        json!({"checkpoint":false,"shot_workers":1,"state_buffers":1})
    );
    assert_eq!(result["results"]["state"], json!([1., 0.]));
}

#[test]
fn custom_states_global_phase_snapshots_marginals_and_paulis() {
    let s = 2f64.sqrt().recip();
    let result = execute(json!({
        "schema_version":1,"num_qubits":2,
        "initial_state":{"kind":"amplitudes","values":[[s,0.],[0.,0.],[0.,0.],[0.,s]]},
        "global_phase": std::f64::consts::FRAC_PI_2,
        "instructions":[{"op":"save","label":"before","query":{"kind":"statevector"}},gate("x",0)],
        "results":[{"label":"phase","query":{"kind":"expectation","terms":[{"pauli":"YX"}]}},
            {"label":"zz","query":{"kind":"expectation","terms":[{"pauli":"ZZ","weight":2.}]}},
            {"label":"norm","query":{"kind":"norm_squared"}}]
    }));
    close(
        result["snapshots"]["before"][0][1].as_f64().unwrap(),
        s,
        1e-14,
    );
    close(
        result["snapshots"]["before"][3][0].as_f64().unwrap(),
        -s,
        1e-14,
    );
    close(result["results"]["phase"].as_f64().unwrap(), 1., 1e-14);
    close(result["results"]["zz"].as_f64().unwrap(), -2., 1e-14);
    close(result["results"]["norm"].as_f64().unwrap(), 1., 1e-14);

    let basis = execute(json!({"schema_version":1,"num_qubits":2,
        "initial_state":{"kind":"basis","index":1},"instructions":[],
        "results":[{"label":"natural","query":{"kind":"probabilities","qubits":[0,1]}},
                   {"label":"reverse","query":{"kind":"probabilities","qubits":[1,0]}}]}));
    assert_eq!(basis["results"]["natural"], json!([0., 1., 0., 0.]));
    assert_eq!(basis["results"]["reverse"], json!([0., 0., 1., 0.]));
}

#[test]
fn noise_is_attached_before_gate_cancellation_and_pauli_channels_are_deterministic() {
    for optimize in [false, true] {
        let result = execute(
            json!({"schema_version":1,"num_qubits":2,"num_clbits":2,"shots":64,
            "optimize":optimize,
            "instructions":[cx(0,1),{"op":"channel","channel":{"kind":"pauli","target":0,"x":1.}},
                            cx(0,1),measure(0,0),measure(1,1)]}),
        );
        assert_eq!(result["counts"], json!({"11":64}));
    }
}

#[test]
fn damping_matches_analytic_distributions() {
    let amplitude = execute(
        json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":16000,"seed":123,
        "instructions":[gate("x",0),{"op":"channel","channel":{"kind":"amplitude_damping","target":0,"gamma":0.3}},
                        measure(0,0)]}),
    );
    close(count(&amplitude, "0") as f64 / 16000., 0.3, 0.016);
    let phase = execute(
        json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":16000,"seed":321,
        "instructions":[gate("h",0),{"op":"channel","channel":{"kind":"phase_damping","target":0,"gamma":0.75}},
                        gate("h",0),measure(0,0)]}),
    );
    close(count(&phase, "0") as f64 / 16000., 0.75, 0.016);
}

#[test]
fn damping_endpoints_handle_zero_weight_branches() {
    for (kind, gamma, measured) in [
        ("amplitude_damping", 0., "1"),
        ("amplitude_damping", 1., "0"),
        ("phase_damping", 1., "1"),
    ] {
        let result = execute(
            json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":32,
            "initial_state":{"kind":"basis","index":1},
            "instructions":[{"op":"channel","channel":{"kind":kind,"target":0,"gamma":gamma}},
                            measure(0,0)]}),
        );
        assert_eq!(count(&result, measured), 32);
    }
}

// A small, independent FP64 density-matrix oracle. No trajectory sampling,
// statevector traversal or compiler code is shared with the implementation.
fn density_step(rho: [[f64; 4]; 4], target: usize, kraus: &[[[f64; 2]; 2]]) -> [[f64; 4]; 4] {
    let mask = 1 << target;
    let expand = |k: &[[f64; 2]; 2], a: usize, b: usize| {
        if (a ^ b) & !mask == 0 {
            k[(a >> target) & 1][(b >> target) & 1]
        } else {
            0.
        }
    };
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let mut v = 0.;
            for k in kraus {
                for (i, row) in rho.iter().enumerate() {
                    for (j, &entry) in row.iter().enumerate() {
                        v += expand(k, a, i) * entry * expand(k, b, j);
                    }
                }
            }
            v
        })
    })
}

#[test]
fn noisy_bell_matches_exact_small_density_oracle_in_fp64_and_fp32() {
    let mut rho = [[0.; 4]; 4];
    for i in [0, 3] {
        for j in [0, 3] {
            rho[i][j] = 0.5;
        }
    }
    let gamma = 0.36;
    rho = density_step(rho, 0, &[[[1., 0.], [0., 0.8]], [[0., 0.6], [0., 0.]]]);
    rho = density_step(
        rho,
        1,
        &[[[1., 0.], [0., 0.5]], [[0., 0.], [0., 0.75f64.sqrt()]]],
    );
    let h = std::f64::consts::FRAC_1_SQRT_2;
    rho = density_step(rho, 0, &[[[h, h], [h, -h]]]);
    rho = density_step(rho, 1, &[[[h, h], [h, -h]]]);
    for precision in ["f64", "f32"] {
        let result = execute(json!({"schema_version":1,"num_qubits":2,"num_clbits":2,
            "precision":precision,"shots":12000,"seed":472,
            "instructions":[gate("h",0),cx(0,1),
                {"op":"channel","channel":{"kind":"amplitude_damping","target":0,"gamma":gamma}},
                {"op":"channel","channel":{"kind":"phase_damping","target":1,"gamma":0.75}},
                gate("h",0),gate("h",1),measure(0,0),measure(1,1)],
            "estimates":[{"label":"mix","terms":[{"pauli":"XX","weight":0.4},
                {"pauli":"ZZ","weight":-0.3},{"pauli":"IZ","weight":0.2}]}]}));
        for (i, row) in rho.iter().enumerate() {
            close(
                count(&result, &format!("{i:02b}")) as f64 / 12000.,
                row[i],
                0.018,
            );
        }
        let (xx, zz, iz) = (0..4).fold((0., 0., 0.), |(xx, zz, iz), i| {
            (
                xx + rho[i][i ^ 3],
                zz + if i == 0 || i == 3 {
                    rho[i][i]
                } else {
                    -rho[i][i]
                },
                iz + if i & 1 == 0 { rho[i][i] } else { -rho[i][i] },
            )
        });
        let estimate = &result["estimates"]["mix"];
        let se = estimate["standard_error"].as_f64().unwrap();
        assert!(se > 0.);
        close(
            estimate["mean"].as_f64().unwrap(),
            0.4 * xx - 0.3 * zz + 0.2 * iz,
            5. * se,
        );
    }
}

#[test]
fn rejects_invalid_programs_and_cli_keeps_legacy_gate_only_contract() {
    let mut req = json!({"schema_version":1,"num_qubits":1,"instructions":[]});
    req["initial_state"] = json!({"kind":"amplitudes","values":[[1.,0.],[1.,0.]]});
    reject(req.clone(), "unit norm");
    req["initial_state"] = json!({"kind":"basis","index":2});
    reject(req.clone(), "basis index");
    req["initial_state"] = json!({"kind":"zero"});
    req["result_limit_bytes"] = json!(16);
    req["results"] = json!([{"label":"state","query":{"kind":"statevector"}}]);
    reject(req.clone(), "result_limit_bytes");
    req["results"] = json!([]);
    req["instructions"] =
        json!([{"op":"channel","channel":{"kind":"pauli","target":0,"x":0.6,"y":0.5}}]);
    req["shots"] = json!(1);
    reject(req.clone(), "Pauli probabilities");
    req["precision"] = json!("f16");
    reject(req, "require f32 or f64");

    let u = json!({"gate":"u","target":0,"matrix":[[[2.,0.],[0.,0.]],[[0.,0.],[1.,0.]]]});
    let old = json!({"num_qubits":1,"gates":[u.clone()]});
    let invalid =
        json!({"schema_version":1,"num_qubits":1,"instructions":[{"op":"gate","gate":u}]});
    let new = json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":2,
        "instructions":[gate("x",0),measure(0,0)]});
    let mut child = Command::new(env!("CARGO_BIN_EXE_statevector"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "{old}\n{invalid}\n{new}").unwrap();
    let response = child.wait_with_output().unwrap();
    assert!(!response.status.success());
    let lines: Vec<Value> = std::str::from_utf8(&response.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines[0]["amplitudes"][0], json!([2., 0.]));
    assert!(lines[1]["error"].as_str().unwrap().contains("unitary"));
    assert_eq!(lines[2]["counts"], json!({"1":2}));
}

#[test]
fn conditional_else_branch_preserves_its_phase_in_a_single_shot() {
    let result = execute(
        json!({"schema_version":1,"num_qubits":1,"num_clbits":1,"shots":1,
        "instructions":[measure(0,0),{"op":"if","bit":0,"value":true,
            "then_gates":[],"else_gates":[{"gate":"x","target":0}],
            "else_phase":std::f64::consts::FRAC_PI_2}],
        "results":[{"label":"state","query":{"kind":"statevector"}}]}),
    );
    let state = result["results"]["state"][1].as_array().unwrap();
    let z = Complex64::new(state[0].as_f64().unwrap(), state[1].as_f64().unwrap());
    assert!((z - Complex64::new(0., 1.)).norm() < 1e-14);
}

#[test]
fn nested_loop_exits_keep_phases_of_only_the_taken_branches() {
    // The first iteration continues. The second flips the bit and breaks. The
    // third must never run. Each taken branch and its iteration adds pi/8.
    let phase = std::f64::consts::FRAC_PI_8;
    let result = execute(json!({
        "schema_version": 1, "num_qubits": 1, "num_clbits": 1, "shots": 1,
        "instructions": [{"op": "for", "iterations": [
            {"phase": phase, "instructions": [
                {"op": "if_else", "mask": 1, "value": 0, "then_phase": phase,
                 "then_instructions": [{"op": "continue"}]},
                gate("x", 0)
            ]},
            {"phase": phase, "instructions": [
                {"op": "if_expr", "condition": {"kind": "literal", "value": 0},
                 "then_instructions": [], "else_phase": phase,
                 "else_instructions": [gate("x", 0), {"op": "break"}]},
                gate("x", 0)
            ]},
            {"instructions": [gate("x", 0)]}
        ]}],
        "results": [{"label": "state", "query": {"kind": "statevector"}}]
    }));
    let amplitude = &result["results"]["state"][1];
    close(amplitude[0].as_f64().unwrap(), 0., 1e-14);
    close(amplitude[1].as_f64().unwrap(), 1., 1e-14);
}

#[test]
fn statevector_transports_agree_across_chunk_boundaries() {
    use base64::{Engine, engine::general_purpose::STANDARD};

    for precision in ["f16", "f32", "f64"] {
        let path = std::env::temp_dir().join(format!(
            "qiskit-rust-state-{}-{precision}.bin",
            std::process::id()
        ));
        // Both occupied basis states fall in the second base64 encoding chunk.
        let program: Program = serde_json::from_value(json!({
            "schema_version": 1, "num_qubits": 8, "precision": precision,
            "instructions": [gate("x", 7), gate("x", 6), gate("h", 0), gate("s", 0)],
            "results": [
                {"label": "pairs", "query": {"kind": "statevector"}},
                {"label": "packed", "query": {"kind": "packed_statevector"}},
                {"label": "binary", "query": {"kind": "binary_statevector"}},
                {"label": "file", "query": {"kind": "statevector_file", "path": path}}
            ]
        }))
        .unwrap();
        let results = program.run().unwrap().results;
        let file = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let ResultValue::Amplitudes(pairs) = &results["pairs"] else {
            panic!()
        };
        let ResultValue::BinaryStatevector { bytes, .. } = &results["binary"] else {
            panic!()
        };
        let ResultValue::PackedStatevector { data, .. } = &results["packed"] else {
            panic!()
        };
        let expected: Vec<_> = pairs
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(expected.len(), 256 * 16);
        assert_eq!(file, expected);
        assert_eq!(bytes, &expected);
        assert_eq!(STANDARD.decode(data).unwrap(), expected);
    }
}
