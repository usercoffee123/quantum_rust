//! Export the production plan to the opt-in FP64 layout experiment.
#[cfg(feature = "layout-experiment")]
fn main() {
    use qiskit_rust::{CompileOptions, CompiledCircuit, Gate};
    use serde::Deserialize;
    use std::io::{self, BufRead};
    #[derive(Deserialize)]
    struct Request {
        qubits: usize,
        gates: Vec<Gate>,
        fusion: bool,
    }
    for line in io::stdin().lock().lines() {
        let req: Request = serde_json::from_str(&line.unwrap()).unwrap();
        let plan = CompiledCircuit::with_options(
            req.qubits,
            &req.gates,
            CompileOptions {
                optimize_cx: req.fusion,
                fusion: req.fusion,
            },
        )
        .unwrap();
        println!(
            "{}",
            serde_json::json!({"operations":plan.layout_experiment_plan(),"stats":plan.stats()})
        );
    }
}

#[cfg(not(feature = "layout-experiment"))]
fn main() {
    eprintln!("Build with --features layout-experiment");
}
