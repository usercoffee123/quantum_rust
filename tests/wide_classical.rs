use qiskit_rust::program::Program;
use serde_json::json;

#[test]
fn wide_stabilizer_and_dense_paths_preserve_memory_and_feedback() {
    let mut request = json!({
        "schema_version": 1, "num_qubits": 3, "num_clbits": 137,
        "shots": 16, "memory": true, "threads": 2,
        "instructions": [
            {"op":"gate","gate":{"gate":"x","target":0}},
            {"op":"measure","qubit":0,"bit":128},
            {"op":"if","bit":128,"value":true,"then_gates":[{"gate":"x","target":1}]},
            {"op":"measure","qubit":1,"bit":65},
            {"op":"measure","qubit":1,"bit":0}
        ]
    });
    let expected: String = (0..137)
        .rev()
        .map(|i| if [0, 65, 128].contains(&i) { '1' } else { '0' })
        .collect();
    for (method, branching) in [
        ("stabilizer", false),
        ("statevector", false),
        ("statevector", true),
    ] {
        request["method"] = json!(method);
        request["shot_branching"] = json!(branching);
        let program: Program = serde_json::from_value(request.clone()).unwrap();
        let result = program.run().unwrap();
        assert_eq!(*result.counts.as_ref().unwrap().get(&expected).unwrap(), 16);
        let memory = result.memory.unwrap();
        assert_eq!(memory.words(), &[1; 16]);
        assert_eq!(memory.upper_words(7), Some([2, 1].as_slice()));
        assert_eq!(
            serde_json::to_value(memory).unwrap(),
            json!(vec![expected.clone(); 16])
        );
    }
}

#[test]
fn typed_expressions_use_widths_and_short_circuit_in_ordinary_and_branched_shots() {
    let input = json!({
        "schema_version": 1, "num_qubits": 2, "num_clbits": 65, "shots": 8, "memory": true,
        "instructions": [
            {"op":"gate","gate":{"gate":"x","target":0}},
            {"op":"measure","qubit":0,"bit":64},
            {"op":"if_expr",
             "condition":{"kind":"binary","operator":"logic_or","width":1,
                "left":{"kind":"binary","operator":"equal","width":1,
                    "left":{"kind":"binary","operator":"add","width":1,
                        "left":{"kind":"bits","bits":[64]},"right":{"kind":"literal","value":1}},
                    "right":{"kind":"literal","value":0}},
                "right":{"kind":"binary","operator":"div","width":1,
                    "left":{"kind":"literal","value":1},"right":{"kind":"literal","value":0}}},
             "then_instructions":[{"op":"gate","gate":{"gate":"x","target":1}}]},
            {"op":"measure","qubit":1,"bit":0}
        ]
    });
    for branching in [false, true] {
        let mut request = input.clone();
        request["shot_branching"] = json!(branching);
        let program: Program = serde_json::from_value(request).unwrap();
        let result = program.run().unwrap();
        assert_eq!(
            result.counts.as_ref().unwrap()[&format!("1{}1", "0".repeat(63))],
            8
        );
    }
}
