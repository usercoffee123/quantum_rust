use super::*;
use serde::Deserialize;
use std::{collections::BTreeMap, fs};

#[derive(Deserialize)]
struct Audit {
    num_qubits: usize,
    workload_sha256: String,
    recipes: BTreeMap<String, Recipe>,
}

#[derive(Deserialize)]
struct Recipe {
    gates: Vec<SourceGate>,
    probe_indices: Vec<usize>,
    fusion: bool,
    blocks: Vec<Block>,
}

#[derive(Deserialize)]
struct Block {
    wires: Vec<usize>,
    indices: Vec<usize>,
}

enum Step {
    Stock(Box<CompiledCircuit>),
    Wide3(Box<(Layout<8>, Gate<8>)>),
    Wide4(Box<(Layout<16>, Gate<16>)>),
}

fn map_wires(mut gate: SourceGate, mut map: impl FnMut(usize) -> usize) -> SourceGate {
    use SourceGate::*;
    match &mut gate {
        Cx { control, target } | Cz { control, target } => {
            *control = map(*control);
            *target = map(*target);
        }
        U2 { targets, .. } => {
            *targets = targets.map(map);
        }
        H { target }
        | X { target }
        | Y { target }
        | Z { target }
        | S { target }
        | T { target }
        | Rx { target, .. }
        | Ry { target, .. }
        | Rz { target, .. }
        | U { target, .. } => {
            *target = map(*target);
        }
    }
    gate
}

fn compile(n: usize, gates: &[SourceGate], fusion: bool) -> CompiledCircuit {
    CompiledCircuit::with_options(
        n,
        gates,
        CompileOptions {
            optimize_cx: true,
            fusion,
        },
    )
    .unwrap()
}

fn experimental_plan(n: usize, recipe: &Recipe) -> Vec<Step> {
    let masks: Vec<_> = recipe
        .gates
        .iter()
        .map(|gate| {
            let mut mask = 0usize;
            map_wires(gate.clone(), |q| {
                mask |= 1 << q;
                q
            });
            mask
        })
        .collect();
    let mut taken = vec![false; masks.len()];
    let mut remaining = recipe.blocks.iter().peekable();
    let mut steps = Vec::new();
    let mut stock = Vec::new();
    for i in 0..masks.len() {
        if taken[i] {
            continue;
        }
        if remaining
            .peek()
            .is_none_or(|b| b.indices.first() != Some(&i))
        {
            stock.push(recipe.gates[i].clone());
            continue;
        }
        if !stock.is_empty() {
            steps.push(Step::Stock(Box::new(compile(n, &stock, recipe.fusion))));
            stock.clear();
        }
        let block = remaining.next().unwrap();
        let wires = &block.wires;
        assert!(wires.windows(2).all(|w| w[0] < w[1]));
        assert!(wires.iter().all(|&q| q < n && q <= 15));
        assert!(block.indices.windows(2).all(|w| w[0] < w[1]));
        let wire_mask = wires.iter().fold(0, |mask, q| mask | 1 << q);
        let mut inside = Vec::new();
        let mut picks = block.indices.iter().copied().peekable();
        for j in i..=*block.indices.last().unwrap() {
            if picks.next_if_eq(&j).is_some() {
                assert!(
                    !taken[j] && masks[j] & !wire_mask == 0,
                    "invalid block membership"
                );
                taken[j] = true;
                inside.push(map_wires(recipe.gates[j].clone(), |q| {
                    wires.binary_search(&q).unwrap()
                }));
            } else if !taken[j] {
                assert_eq!(
                    masks[j] & wire_mask,
                    0,
                    "block crosses a noncommuting dependency"
                );
            }
        }
        steps.push(match wires.len() {
            3 => Step::Wide3(Box::new((Layout::new(wires), Gate::from_source(&inside)))),
            4 => Step::Wide4(Box::new((Layout::new(wires), Gate::from_source(&inside)))),
            _ => panic!("recipe is not 3- or 4-wire fusion"),
        });
    }
    assert!(
        remaining.next().is_none(),
        "recipe contains an unused block"
    );
    if !stock.is_empty() {
        steps.push(Step::Stock(Box::new(compile(n, &stock, recipe.fusion))));
    }
    steps
}

fn wide<const D: usize>(
    layout: &Layout<D>,
    gate: &Gate<D>,
    state: &mut TypedStateVector<Complex32>,
    pool: Option<&rayon::ThreadPool>,
    tile: usize,
) {
    let data = state.layout_experiment_amplitudes_mut();
    // SAFETY: num_complex::Complex32 is repr(C) with two adjacent f32 fields in
    // real/imaginary order. [f32; 2] has the same size and alignment, accepts
    // the same bit patterns, and the returned slice borrows the whole buffer uniquely.
    let pairs =
        unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<Pair>(), data.len()) };
    if let Some(pool) = pool {
        pool.install(|| gate.apply(layout, pairs, Backend::RealGemm, tile, true));
    } else {
        gate.apply(layout, pairs, Backend::RealGemm, tile, false);
    }
}

fn execute(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<Complex32>,
    steps: &[Step],
    pool: Option<&rayon::ThreadPool>,
    tile: usize,
) {
    for step in steps {
        match step {
            Step::Stock(program) => executor.run_compiled(state, program).unwrap(),
            Step::Wide3(block) => wide(&block.0, &block.1, state, pool, tile),
            Step::Wide4(block) => wide(&block.0, &block.1, state, pool, tile),
        }
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    (sorted[sorted.len() / 2] + sorted[(sorted.len() - 1) / 2]) * 0.5
}

pub(super) fn run(args: &[String]) {
    if !(4..=5).contains(&args.len()) {
        eprintln!(
            "Usage: accelerate_dense --saved AUDIT_JSON WORKERS ROUNDS TILE_GROUPS [CASE_SUBSTRING|!EXCLUDE_SUBSTRING]"
        );
        std::process::exit(2);
    }
    let audit: Audit = serde_json::from_slice(&fs::read(&args[0]).unwrap()).unwrap();
    let [workers, rounds, tile]: [usize; 3] = std::array::from_fn(|i| args[i + 1].parse().unwrap());
    let filter = args.get(4).map_or("", String::as_str);
    let n = audit.num_qubits;
    assert!((3..=26).contains(&n) && (1..=64).contains(&workers) && rounds > 0);
    assert!((1..=8192).contains(&tile));
    let executor = CpuExecutor::new(workers).unwrap();
    let pool = (workers > 1).then(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
    });
    let mut state = TypedStateVector::<Complex32>::with_memory_limit(n, 512 << 20).unwrap();
    let mut rows = Vec::new();
    for (name, recipe) in audit.recipes.iter().filter(|(name, _)| {
        filter
            .strip_prefix('!')
            .map_or_else(|| name.contains(filter), |s| !name.contains(s))
    }) {
        let time = Instant::now();
        let stock = compile(n, &recipe.gates, recipe.fusion);
        let stock_compile = time.elapsed().as_secs_f64();
        let time = Instant::now();
        let experimental = experimental_plan(n, recipe);
        let wide_compile = time.elapsed().as_secs_f64();
        let mut durations = [Vec::new(), Vec::new()];
        let mut runs = Vec::new();
        let mut correctness = [None, None];
        assert!(!recipe.probe_indices.is_empty());
        for round in 0..rounds {
            for engine in [(round + rows.len()) % 2, (round + rows.len() + 1) % 2] {
                state.reset();
                let time = Instant::now();
                if engine == 0 {
                    executor.run_compiled(&mut state, &stock).unwrap();
                } else {
                    execute(&executor, &mut state, &experimental, pool.as_ref(), tile);
                }
                let seconds = time.elapsed().as_secs_f64();
                durations[engine].push(seconds);
                let method = ["stock", "wide"][engine];
                runs.push(json!({"round": round, "method": method, "execution_seconds": seconds}));
                if correctness[engine].is_none() {
                    let probes: Vec<_> = recipe
                        .probe_indices
                        .iter()
                        .map(|&i| state.amplitudes()[i])
                        .collect();
                    correctness[engine] = Some((state.norm_sqr(), probes));
                }
            }
        }
        let [reference, tested] = correctness.map(Option::unwrap);
        let probe_max = reference.1.iter().map(|a| a.norm()).fold(0., f32::max);
        let max_error = reference
            .1
            .iter()
            .zip(&tested.1)
            .map(|(a, b)| (a - b).norm())
            .fold(0., f32::max);
        assert!(
            (reference.0 - 1.).abs() < 3e-4 && (tested.0 - 1.).abs() < 3e-4,
            "{name}: norm drift"
        );
        assert!(
            max_error <= 2e-7f32.max(probe_max * 5e-4),
            "{name}: probe mismatch {max_error}"
        );
        let [stock_median, wide_median] = durations.each_ref().map(|v| median(v));
        let ratio = stock_median / wide_median;
        eprintln!("{name:<28} {stock_median:.3} -> {wide_median:.3} s ({ratio:.2}x)");
        rows.push(json!({"name": name, "source_gates": recipe.gates.len(),
            "three_wire_blocks": recipe.blocks.iter().filter(|b| b.wires.len() == 3).count(),
            "four_wire_blocks": recipe.blocks.iter().filter(|b| b.wires.len() == 4).count(),
            "fused_source_gates": recipe.blocks.iter().map(|b| b.indices.len()).sum::<usize>(),
            "stock_compile_seconds": stock_compile, "wide_compile_seconds": wide_compile,
            "stock_median_seconds": stock_median, "wide_median_seconds": wide_median,
            "stock_over_wide": ratio, "probe_max_error": max_error, "probe_reference_peak": probe_max,
            "probe_count": reference.1.len(), "stock_norm_squared": reference.0, "wide_norm_squared": tested.0,
            "runs": runs}));
    }
    assert!(
        !rows.is_empty(),
        "no experimental recipes match the requested case"
    );
    println!("{}", serde_json::to_string_pretty(&json!({"qubits": n, "workers": workers,
        "rounds": rounds, "tile_groups":tile, "precision":"f32", "workload_sha256": audit.workload_sha256,
        "state_bytes": state.state_bytes(), "method":"accelerate_sgemm", "cases": rows})).unwrap());
}

#[cfg(test)]
#[test]
fn saved_plan_matches_every_amplitude_with_strided_wires_and_skipped_gates() {
    use SourceGate::*;
    let n = 8;
    let gates = vec![
        H { target: 1 },
        H { target: 2 },
        H { target: 4 },
        Cx {
            control: 1,
            target: 4,
        },
        Ry {
            target: 4,
            theta: 0.32,
        },
        H { target: 7 },
        Cx {
            control: 7,
            target: 4,
        },
        H { target: 0 },
        Cz {
            control: 2,
            target: 3,
        },
        H { target: 5 },
        Cx {
            control: 0,
            target: 5,
        },
        H { target: 6 },
        Cx {
            control: 5,
            target: 6,
        },
        Rx {
            target: 3,
            theta: -0.25,
        },
        Cx {
            control: 6,
            target: 3,
        },
        Cz {
            control: 3,
            target: 7,
        },
    ];
    let recipe = Recipe {
        gates,
        probe_indices: vec![],
        fusion: true,
        blocks: vec![
            Block {
                wires: vec![1, 4, 7],
                indices: vec![0, 2, 3, 4, 5, 6],
            },
            Block {
                wires: vec![0, 3, 5, 6],
                indices: vec![9, 10, 11, 12, 13, 14],
            },
        ],
    };
    // Gate 8 is a fence for the second block, which starts after it.
    let mut expected = TypedStateVector::<Complex64>::new(n).unwrap();
    expected.apply_all(&recipe.gates).unwrap();
    let mut state = TypedStateVector::<Complex32>::new(n).unwrap();
    let plan = experimental_plan(n, &recipe);
    assert!(plan.iter().any(|step| matches!(step, Step::Wide3(_))));
    assert!(plan.iter().any(|step| matches!(step, Step::Wide4(_))));
    execute(&CpuExecutor::new(1).unwrap(), &mut state, &plan, None, 13);
    for (a, b) in state.amplitudes().iter().zip(expected.amplitudes()) {
        assert!((Complex64::new(a.re as f64, a.im as f64) - b).norm() < 1e-7);
    }
}
