use super::measurement::{Rng, split, valid_norm};
use crate::{
    Amplitude, Complex64, CpuExecutor, Gate, SimError, TypedStateVector, error, execution,
};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Channel {
    Pauli {
        target: usize,
        #[serde(default)]
        x: f64,
        #[serde(default)]
        y: f64,
        #[serde(default)]
        z: f64,
    },
    AmplitudeDamping {
        target: usize,
        gamma: f64,
    },
    PhaseDamping {
        target: usize,
        gamma: f64,
    },
}

pub(super) fn probability(p: f64) -> bool {
    (0. ..=1.).contains(&p)
}

impl Channel {
    pub(super) fn validate(&self, n: usize) -> Result<(), SimError> {
        let target = match *self {
            Self::Pauli { target, x, y, z } => {
                if ![x, y, z].into_iter().all(probability) || x + y + z > 1. + f64::EPSILON {
                    return Err(error(
                        "Pauli probabilities must be in [0, 1] and sum to at most one",
                    ));
                }
                target
            }
            Self::AmplitudeDamping { target, gamma } | Self::PhaseDamping { target, gamma } => {
                if !probability(gamma) {
                    return Err(error("damping gamma must be in [0, 1]"));
                }
                target
            }
        };
        if target >= n {
            return Err(error("noise target qubit outside register"));
        }
        Ok(())
    }

    pub(super) fn apply<A: Amplitude>(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        rng: &mut Rng,
    ) -> Result<(), SimError> {
        match *self {
            Self::Pauli { target, x, y, z } => {
                let u = rng.uniform();
                let gate = if u < x {
                    Gate::X { target }
                } else if u < x + y {
                    Gate::Y { target }
                } else if u < x + y + z {
                    Gate::Z { target }
                } else {
                    return Ok(());
                };
                executor.run(state, &[gate])
            }
            Self::AmplitudeDamping { target, gamma } => {
                damp(executor, state, rng, target, gamma, true)
            }
            Self::PhaseDamping { target, gamma } => {
                damp(executor, state, rng, target, gamma, false)
            }
        }
    }
}

fn damp<A: Amplitude>(
    executor: &CpuExecutor,
    state: &mut TypedStateVector<A>,
    rng: &mut Rng,
    target: usize,
    gamma: f64,
    lowers: bool,
) -> Result<(), SimError> {
    if gamma == 0. {
        return Ok(());
    }
    let [p0, p1] = split(state, target);
    let norm = valid_norm(p0 + p1)?;
    let survived = p0 + (1. - gamma) * p1;
    let jump = gamma * p1 > 0. && rng.uniform() * norm >= survived;
    let coefficient = |value| A::coefficient(Complex64::new(value, 0.));
    executor.execute(state, |state, parallel| {
        if jump {
            // Both jump operators take their surviving amplitudes from the bit-one slice.
            let scale = coefficient(1. / p1.sqrt());
            execution::pairs(&mut state.data, target, parallel, |_, a, b| {
                let value = A::store(A::real_scale(scale, b.load()));
                if lowers {
                    *a = value;
                    *b = A::zero();
                } else {
                    *a = A::zero();
                    *b = value;
                }
            });
        } else {
            let low = coefficient(1. / survived.sqrt());
            let high = coefficient(((1. - gamma) / survived).sqrt());
            execution::pairs(&mut state.data, target, parallel, |_, a, b| {
                *a = A::store(A::real_scale(low, a.load()));
                *b = A::store(A::real_scale(high, b.load()));
            });
        }
    });
    Ok(())
}
