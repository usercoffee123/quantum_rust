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
    /// An explicit probability distribution over two-qubit Pauli products.
    PauliPair {
        /// The rightmost Pauli acts on `targets[0]` (Aer label order).
        targets: [usize; 2],
        terms: Vec<PauliPairTerm>,
    },
    AmplitudeDamping {
        target: usize,
        gamma: f64,
    },
    PhaseDamping {
        target: usize,
        gamma: f64,
    },
    /// One or two ordered targets. The first target is the low matrix index bit.
    Kraus {
        targets: Vec<usize>,
        operators: Vec<Vec<Vec<[f64; 2]>>>,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauliPairTerm {
    /// Exactly two upper-case `I`, `X`, `Y`, or `Z` factors.
    pub pauli: String,
    pub probability: f64,
}

pub(super) fn probability(p: f64) -> bool {
    (0. ..=1.).contains(&p)
}

pub(super) struct DampingOutcome {
    p1: f64,
    norm: f64,
    gamma: f64,
    survived: f64,
}

impl DampingOutcome {
    pub fn new<A: Amplitude>(
        state: &TypedStateVector<A>,
        target: usize,
        gamma: f64,
    ) -> Result<Self, SimError> {
        let [p0, p1] = split(state, target);
        let norm = valid_norm(p0 + p1)?;
        let survived = p0 + (1. - gamma) * p1;
        Ok(Self {
            p1,
            norm,
            gamma,
            survived,
        })
    }

    pub fn draw(&self, rng: &mut Rng) -> bool {
        self.gamma * self.p1 > 0. && rng.uniform() * self.norm >= self.survived
    }

    pub fn apply<A: Amplitude>(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        target: usize,
        lowers: bool,
        jump: bool,
    ) {
        let Self {
            p1,
            gamma,
            survived,
            ..
        } = *self;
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
    }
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
            Self::PauliPair { targets, ref terms } => {
                if targets[0] == targets[1] || targets.iter().any(|&q| q >= n) {
                    return Err(error(
                        "Pauli pair targets must be distinct qubits inside the register",
                    ));
                }
                return validate_pauli_pair(terms);
            }
            Self::AmplitudeDamping { target, gamma } | Self::PhaseDamping { target, gamma } => {
                if !probability(gamma) {
                    return Err(error("damping gamma must be in [0, 1]"));
                }
                target
            }
            Self::Kraus {
                ref targets,
                ref operators,
            } => {
                return super::kraus::validate(targets, operators, n);
            }
        };
        if target >= n {
            return Err(error("noise target qubit outside register"));
        }
        Ok(())
    }

    /// True when a sampled Pauli product is just a basis-index XOR for terminal readout.
    pub(super) fn has_terminal_bit_flips(&self) -> bool {
        matches!(self, Self::Pauli { .. } | Self::PauliPair { .. })
    }

    pub(super) fn terminal_bit_flips(&self, rng: &mut Rng) -> usize {
        let flips = |factor| usize::from(matches!(factor, b'X' | b'Y'));
        match *self {
            Self::Pauli { target, x, y, z } => flips(draw_pauli(x, y, z, rng)) << target,
            Self::PauliPair { targets, ref terms } => {
                let pauli = draw_pauli_pair(terms, rng).as_bytes();
                (flips(pauli[1]) << targets[0]) | (flips(pauli[0]) << targets[1])
            }
            _ => unreachable!("terminal sampling only supports Pauli channels"),
        }
    }

    pub(super) fn apply<A: Amplitude>(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        rng: &mut Rng,
    ) -> Result<(), SimError> {
        match *self {
            Self::Pauli { .. } | Self::PauliPair { .. } => {
                self.apply_pauli_outcome(executor, state, self.sample_pauli_outcome(rng))
            }
            Self::AmplitudeDamping { target, gamma } => {
                damp(executor, state, rng, target, gamma, true)
            }
            Self::PhaseDamping { target, gamma } => {
                damp(executor, state, rng, target, gamma, false)
            }
            Self::Kraus {
                ref targets,
                ref operators,
            } => super::kraus::apply(state, targets, operators, rng),
        }
    }

    pub(super) fn sample_paulis(&self, rng: &mut Rng) -> [Option<Gate>; 2] {
        self.pauli_outcome_gates(self.sample_pauli_outcome(rng))
    }

    pub(super) fn sample_pauli_outcome(&self, rng: &mut Rng) -> usize {
        match *self {
            Self::Pauli { x, y, z, .. } => pauli_id(draw_pauli(x, y, z, rng)).unwrap() as usize,
            Self::PauliPair { ref terms, .. } => {
                let pauli = draw_pauli_pair(terms, rng).as_bytes();
                (4 * pauli_id(pauli[0]).unwrap() + pauli_id(pauli[1]).unwrap()) as usize
            }
            _ => unreachable!("only Pauli channels produce Pauli gates"),
        }
    }

    fn pauli_outcome_gates(&self, outcome: usize) -> [Option<Gate>; 2] {
        let factors = *b"IXYZ";
        match *self {
            Self::Pauli { target, .. } => [pauli_gate(factors[outcome], target), None],
            Self::PauliPair { targets, .. } => [
                pauli_gate(factors[outcome % 4], targets[0]),
                pauli_gate(factors[outcome / 4], targets[1]),
            ],
            _ => unreachable!("only Pauli channels produce Pauli gates"),
        }
    }

    pub(super) fn apply_pauli_outcome<A: Amplitude>(
        &self,
        executor: &CpuExecutor,
        state: &mut TypedStateVector<A>,
        outcome: usize,
    ) -> Result<(), SimError> {
        match self.pauli_outcome_gates(outcome) {
            [Some(low), Some(high)] => executor.run(state, &[low, high]),
            [Some(gate), None] | [None, Some(gate)] => executor.run(state, &[gate]),
            [None, None] => Ok(()),
        }
    }
}

fn draw_pauli(x: f64, y: f64, z: f64, rng: &mut Rng) -> u8 {
    let u = rng.uniform();
    if u < x {
        b'X'
    } else if u < x + y {
        b'Y'
    } else if u < x + y + z {
        b'Z'
    } else {
        b'I'
    }
}

fn pauli_id(label: u8) -> Option<u32> {
    match label {
        b'I' => Some(0),
        b'X' => Some(1),
        b'Y' => Some(2),
        b'Z' => Some(3),
        _ => None,
    }
}

fn validate_pauli_pair(terms: &[PauliPairTerm]) -> Result<(), SimError> {
    if !(1..=16).contains(&terms.len()) {
        return Err(error(
            "Pauli pair requires from one to sixteen explicit terms",
        ));
    }
    let mut seen = 0u16;
    let mut total = 0.;
    for term in terms {
        let factors = match term.pauli.as_bytes() {
            &[left, right] => pauli_id(left).zip(pauli_id(right)),
            _ => None,
        };
        let (left, right) = factors.ok_or_else(|| {
            error("Pauli pair labels must contain exactly two I, X, Y, or Z factors")
        })?;
        let flag = 1 << (4 * left + right);
        if seen & flag != 0 {
            return Err(error("duplicate Pauli pair label"));
        }
        seen |= flag;
        if !probability(term.probability) {
            return Err(error(
                "Pauli pair probabilities must be finite and in [0, 1]",
            ));
        }
        total += term.probability;
    }
    if (total - 1.).abs() > 1e-12 {
        return Err(error("Pauli pair probabilities must sum to one"));
    }
    Ok(())
}

fn draw_pauli_pair<'a>(terms: &'a [PauliPairTerm], rng: &mut Rng) -> &'a str {
    let total: f64 = terms.iter().map(|term| term.probability).sum();
    let draw = rng.uniform() * total;
    let mut cdf = 0.;
    let mut last = None;
    for term in terms {
        if term.probability > 0. {
            last = Some(term.pauli.as_str());
            cdf += term.probability;
            if draw < cdf {
                return &term.pauli;
            }
        }
    }
    // The upper endpoint may round up to the total, but a zero-weight term can never occur.
    last.expect("validated Pauli pair must have a positive term")
}

fn pauli_gate(factor: u8, target: usize) -> Option<Gate> {
    match factor {
        b'I' => None,
        b'X' => Some(Gate::X { target }),
        b'Y' => Some(Gate::Y { target }),
        b'Z' => Some(Gate::Z { target }),
        _ => unreachable!("validated Pauli factor"),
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
    let outcomes = DampingOutcome::new(state, target, gamma)?;
    outcomes.apply(executor, state, target, lowers, outcomes.draw(rng));
    Ok(())
}
