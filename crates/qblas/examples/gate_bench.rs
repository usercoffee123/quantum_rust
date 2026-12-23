//! Compare prepared scalar and runtime-selected dense kernels on one CPU thread.

use qblas::{Complex32, Complex64, Kernel, KernelError, PreparedGate32, PreparedGate64};
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

struct Settings {
    qubits: usize,
    repeats: usize,
    warmups: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let qubits = args.next();
    if matches!(qubits.as_deref(), Some("--help" | "-h")) {
        println!("Usage  gate_bench [qubits=14] [repeats=5] [warmups=2]");
        return Ok(());
    }
    let config = Settings {
        qubits: qubits.as_deref().unwrap_or("14").parse()?,
        repeats: args.next().as_deref().unwrap_or("5").parse()?,
        warmups: args.next().as_deref().unwrap_or("2").parse()?,
    };
    if args.next().is_some() || config.qubits < 4 || config.repeats == 0 {
        return Err(
            "provide at least four qubits, one timed repeat, and up to three arguments".into(),
        );
    }
    let shift = config.qubits.try_into()?;
    let len = 1usize
        .checked_shl(shift)
        .ok_or("state length overflows usize")?;
    let mut input = Vec::new();
    input.try_reserve_exact(len)?;
    let magnitude = (len as f64).sqrt().recip();
    input.extend((0..len).map(|i| Complex64::from_polar(magnitude, i as f64 * 0.37)));
    let input32: Vec<_> = input.iter().copied().map(to_f32).collect();
    let selected = Kernel::detect();
    println!(
        "qubits,width,layout,targets,precision,mode,isa,repeats,warmups,median_ms,ns_per_amp,relative_l2,norm_squared"
    );
    run_gate::<2>(&config, &input, &input32, selected)?;
    run_gate::<4>(&config, &input, &input32, selected)?;
    run_gate::<8>(&config, &input, &input32, selected)?;
    run_gate::<16>(&config, &input, &input32, selected)?;
    Ok(())
}

fn to_f32(z: Complex64) -> Complex32 {
    Complex32::new(z.re as f32, z.im as f32)
}

fn run_gate<const D: usize>(
    config: &Settings,
    input: &[Complex64],
    input32: &[Complex32],
    selected: Kernel,
) -> Result<(), Box<dyn Error>> {
    let width = D.ilog2() as usize;
    let scale = (D as f64).sqrt().recip();
    let matrix = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let phase = std::f64::consts::TAU * (row * column) as f64 / D as f64;
            Complex64::from_polar(scale, phase)
        })
    });
    let matrix32 = matrix.map(|row: [Complex64; D]| row.map(to_f32));
    for (layout, lower) in [("low", 0), ("high", config.qubits - width)] {
        let targets: Vec<_> = (lower..lower + width).collect();
        let gate32 = PreparedGate32::<D>::new(&targets, &matrix32)?;
        let gate64 = PreparedGate64::<D>::new(&targets, &matrix)?;
        let f32_result = measure(
            config,
            input32,
            selected,
            |state, kernel| gate32.apply(state, kernel),
            |z| Complex64::new(z.re as f64, z.im as f64),
        )?;
        let f64_result = measure(
            config,
            input,
            selected,
            |state, kernel| gate64.apply(state, kernel),
            |z| z,
        )?;
        let targets = targets
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("/");
        report(
            config, width, layout, &targets, "f32", selected, f32_result, 5e-6,
        )?;
        report(
            config, width, layout, &targets, "f64", selected, f64_result, 3e-13,
        )?;
    }
    Ok(())
}

struct Measurement {
    seconds: [f64; 2],
    norm_squared: [f64; 2],
    relative_l2: f64,
}

fn measure<T: Copy>(
    config: &Settings,
    input: &[T],
    selected: Kernel,
    apply: impl Fn(&mut [T], Kernel) -> Result<(), KernelError>,
    widen: impl Fn(T) -> Complex64,
) -> Result<Measurement, Box<dyn Error>> {
    let mut states = [input.to_vec(), input.to_vec()];
    let mut samples = [Vec::new(), Vec::new()];
    let kernels = [Kernel::scalar(), selected];
    let total = config
        .repeats
        .checked_add(config.warmups)
        .ok_or("sample count overflow")?;
    for i in 0..total {
        for j in [i % 2, (i + 1) % 2] {
            states[j].copy_from_slice(input);
            let start = Instant::now();
            apply(black_box(&mut states[j]), kernels[j])?;
            let duration = start.elapsed().as_secs_f64();
            if i >= config.warmups {
                samples[j].push(duration);
            }
        }
    }
    let seconds = samples.map(|mut times| {
        times.sort_unstable_by(f64::total_cmp);
        (times[(times.len() - 1) / 2] + times[times.len() / 2]) * 0.5
    });
    let norm_squared =
        [0, 1].map(|j| compensated_sum(states[j].iter().map(|&value| widen(value).norm_sqr())));
    let squared_error = compensated_sum(
        states[0]
            .iter()
            .zip(&states[1])
            .map(|(&scalar, &simd)| (widen(scalar) - widen(simd)).norm_sqr()),
    );
    Ok(Measurement {
        seconds,
        norm_squared,
        relative_l2: (squared_error / norm_squared[0]).sqrt(),
    })
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.;
    let mut correction = 0.;
    for value in values {
        let adjusted = value - correction;
        let next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    sum
}

fn report(
    config: &Settings,
    width: usize,
    layout: &str,
    targets: &str,
    precision: &str,
    selected: Kernel,
    measurement: Measurement,
    tolerance: f64,
) -> Result<(), Box<dyn Error>> {
    if !measurement.relative_l2.is_finite()
        || measurement.relative_l2 > tolerance
        || measurement
            .norm_squared
            .iter()
            .any(|&norm| !norm.is_finite() || (norm - 1.).abs() > tolerance)
    {
        return Err(format!(
            "{precision} {layout} {width}-qubit gate has norms {:?} and relative L2 error {:.3e}",
            measurement.norm_squared, measurement.relative_l2,
        )
        .into());
    }
    for (i, (mode, kernel)) in [("scalar", Kernel::scalar()), ("auto", selected)]
        .into_iter()
        .enumerate()
    {
        let seconds = measurement.seconds[i];
        let ns_per_amp = seconds * 1e9 / (1usize << config.qubits) as f64;
        println!(
            "{},{width},{layout},{targets},{precision},{mode},{},{},{},{:.6},{ns_per_amp:.6},{:.3e},{:.12}",
            config.qubits,
            kernel.name(),
            config.repeats,
            config.warmups,
            seconds * 1e3,
            measurement.relative_l2,
            measurement.norm_squared[i]
        );
    }
    Ok(())
}
