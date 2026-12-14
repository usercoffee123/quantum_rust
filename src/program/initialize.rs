use super::measurement::{Rng, collapse};
use super::{InitialState, Program, SimulationMethod};
use crate::{Amplitude, Complex64, CpuExecutor, Gate, SimError, TypedStateVector, error};
use std::collections::BTreeSet;

pub(super) fn validate(
    program: &Program,
    method: SimulationMethod,
    targets: &[usize],
    state: &InitialState,
) -> Result<(), SimError> {
    if targets.is_empty() || targets.iter().copied().collect::<BTreeSet<_>>().len() != targets.len()
    {
        return Err(error("initialize requires distinct targets"));
    }
    for &target in targets {
        program.validate_qubit(target)?;
    }
    if !matches!(
        method,
        SimulationMethod::Statevector | SimulationMethod::DensityMatrix
    ) && matches!(state, InitialState::Amplitudes { .. })
    {
        return Err(error(
            "this simulation method requires a zero or basis state for initialization",
        ));
    }
    state.validate(targets.len())
}

pub(super) fn apply<A: Amplitude>(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<A>,
    targets: &[usize],
    initial: &InitialState,
    rng: &mut Rng,
) -> Result<(), SimError> {
    for &target in targets {
        collapse(executor, state, target, rng, true)?;
    }
    prepare(executor, state, targets, initial)
}

pub(super) fn prepare<A: Amplitude>(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<A>,
    targets: &[usize],
    initial: &InitialState,
) -> Result<(), SimError> {
    match initial {
        InitialState::Zero => {}
        InitialState::Basis { index } => {
            for (bit, &target) in targets.iter().enumerate() {
                if index >> bit & 1 != 0 {
                    executor.run(state, &[Gate::X { target }])?;
                }
            }
        }
        InitialState::Amplitudes { values } => {
            let mask = targets.iter().fold(0, |mask, target| mask | (1 << target));
            let coefficients: Vec<_> = values
                .iter()
                .enumerate()
                .map(|(index, &[re, im])| {
                    let offset = targets.iter().enumerate().fold(0, |offset, (bit, target)| {
                        offset | (((index >> bit) & 1) << target)
                    });
                    (offset, A::coefficient(Complex64::new(re, im)))
                })
                .collect();
            for base in (0..state.data.len()).filter(|index| index & mask == 0) {
                let amplitude = state.data[base].load();
                for &(offset, coefficient) in &coefficients {
                    state.data[base | offset] = A::store(amplitude * coefficient);
                }
            }
        }
    }
    Ok(())
}
