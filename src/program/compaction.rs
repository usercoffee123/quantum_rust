use super::{Channel, InitialState, Instruction, MAX_CONDITIONAL_DEPTH, Program};
use crate::{Gate, Precision};
use std::collections::BTreeSet;

impl Program {
    /// Compaction is only safe when no output exposes the full quantum register.
    pub(super) fn compact_for_execution(&self) -> Option<Self> {
        if self.shots.is_none() || !self.results.is_empty() || !self.estimates.is_empty() {
            return None;
        }
        self.compact_terminal()
            .or_else(|| self.compact_samples_under_pressure())
    }

    /// Keep only the wires referenced by an ideal terminal measurement program.
    fn compact_terminal(&self) -> Option<Self> {
        if self.num_qubits >= usize::BITS as usize {
            return None;
        }
        let basis = match self.initial_state {
            InitialState::Zero => 0,
            InitialState::Basis { index } if index < 1 << self.num_qubits => index,
            _ => return None,
        };

        let mut active = 0;
        let mut measured = false;
        for instruction in &self.instructions {
            match instruction {
                Instruction::Gate { gate } if !measured => {
                    if let Some([a, b]) = gate.pair() {
                        add_wire(&mut active, self.num_qubits, a)?;
                        add_wire(&mut active, self.num_qubits, b)?;
                    } else {
                        add_wire(&mut active, self.num_qubits, gate.target())?;
                    }
                }
                Instruction::Measure { qubit, .. } => {
                    add_wire(&mut active, self.num_qubits, *qubit)?;
                    measured = true;
                }
                _ => return None,
            }
        }
        // Keep wires with readout rules so the normal planner validates all rules.
        for error in &self.readout_errors {
            add_wire(&mut active, self.num_qubits, error.qubit)?;
        }
        for group in &self.correlated_readout {
            for &qubit in &group.qubits {
                add_wire(&mut active, self.num_qubits, qubit)?;
            }
        }
        let width = active.count_ones() as usize;
        if !measured || width == self.num_qubits {
            return None;
        }

        // Ascending wire order preserves the order of occupied basis indices.
        let remap = |wire: usize| (active & ((1usize << wire) - 1)).count_ones() as usize;
        let mut compact = self.clone();
        compact.num_qubits = width;
        if matches!(self.initial_state, InitialState::Basis { .. }) {
            let mut index = 0;
            let mut set = basis & active;
            while set != 0 {
                index |= 1 << remap(set.trailing_zeros() as usize);
                set &= set - 1;
            }
            compact.initial_state = InitialState::Basis { index };
        }
        compact.visit_sample_wires(|wire| {
            *wire = remap(*wire);
            Some(())
        })?;
        Some(compact)
    }

    /// Compact count-only programs allocated against a physical device layout.
    fn compact_samples_under_pressure(&self) -> Option<Self> {
        let bytes_per_amplitude = match self.precision {
            Precision::F16 => 4,
            Precision::F32 => 8,
            Precision::F64 => 16,
        };
        if u32::try_from(self.num_qubits)
            .ok()
            .and_then(|width| 1usize.checked_shl(width))
            .and_then(|amplitudes| amplitudes.checked_mul(bytes_per_amplitude))
            .is_some_and(|bytes| bytes <= self.memory_limit_bytes && bytes <= isize::MAX as usize)
        {
            return None;
        }
        let basis = match self.initial_state {
            InitialState::Zero => None,
            InitialState::Basis { index }
                if self.num_qubits >= usize::BITS as usize || index < 1 << self.num_qubits =>
            {
                Some(index)
            }
            _ => return None,
        };

        let mut compact = self.clone();
        let mut active = BTreeSet::new();
        compact.visit_sample_wires(|wire| {
            if *wire >= self.num_qubits {
                return None;
            }
            active.insert(*wire);
            Some(())
        })?;
        if active.len() >= self.num_qubits || active.len() >= usize::BITS as usize {
            return None;
        }
        let wires: Vec<_> = active.into_iter().collect();
        let remap = |wire| wires.binary_search(&wire).ok();
        compact.num_qubits = wires.len();
        compact.visit_sample_wires(|wire| {
            *wire = remap(*wire)?;
            Some(())
        })?;
        if let Some(basis) = basis {
            let index = wires.iter().enumerate().fold(0, |bits, (i, &wire)| {
                bits | ((u32::try_from(wire)
                    .ok()
                    .and_then(|shift| basis.checked_shr(shift))
                    .unwrap_or(0)
                    & 1)
                    << i)
            });
            compact.initial_state = InitialState::Basis { index };
        }
        Some(compact)
    }

    fn visit_sample_wires(
        &mut self,
        mut visit: impl FnMut(&mut usize) -> Option<()>,
    ) -> Option<()> {
        visit_instructions(&mut self.instructions, 0, &mut visit)?;
        for rule in &mut self.readout_errors {
            visit(&mut rule.qubit)?;
        }
        for group in &mut self.correlated_readout {
            group.qubits.iter_mut().try_for_each(&mut visit)?;
        }
        Some(())
    }
}

fn add_wire(active: &mut usize, width: usize, wire: usize) -> Option<()> {
    if wire >= width {
        return None;
    }
    *active |= 1 << wire;
    Some(())
}

fn visit_instructions(
    instructions: &mut [Instruction],
    depth: usize,
    visit: &mut impl FnMut(&mut usize) -> Option<()>,
) -> Option<()> {
    if depth > MAX_CONDITIONAL_DEPTH {
        return None;
    }
    for instruction in instructions {
        match instruction {
            Instruction::Gate { gate } => visit_gate(gate, visit)?,
            Instruction::Measure { qubit, .. } | Instruction::Reset { qubit } => visit(qubit)?,
            Instruction::Initialize { targets, .. } => {
                targets.iter_mut().try_for_each(&mut *visit)?
            }
            Instruction::If {
                then_gates,
                else_gates,
                ..
            } => {
                for gate in then_gates.iter_mut().chain(else_gates) {
                    visit_gate(gate, visit)?;
                }
            }
            Instruction::IfElse {
                then_instructions,
                else_instructions,
                ..
            }
            | Instruction::IfExpr {
                then_instructions,
                else_instructions,
                ..
            } => {
                visit_instructions(then_instructions, depth + 1, visit)?;
                visit_instructions(else_instructions, depth + 1, visit)?;
            }
            Instruction::While { instructions, .. } => {
                visit_instructions(instructions, depth + 1, visit)?;
            }
            Instruction::For { iterations } => {
                for iteration in iterations {
                    visit_instructions(&mut iteration.instructions, depth + 1, visit)?;
                }
            }
            Instruction::Store { .. } | Instruction::Break | Instruction::Continue => {}
            Instruction::Channel { channel } => match channel {
                Channel::Pauli { target, .. }
                | Channel::AmplitudeDamping { target, .. }
                | Channel::PhaseDamping { target, .. } => visit(target)?,
                Channel::PauliPair { targets, .. } => {
                    targets.iter_mut().try_for_each(&mut *visit)?
                }
                Channel::Kraus { targets, .. } => targets.iter_mut().try_for_each(&mut *visit)?,
            },
            Instruction::Save { .. }
            | Instruction::SaveSampled { .. }
            | Instruction::SaveEstimate { .. } => return None,
        }
    }
    Some(())
}

fn visit_gate(gate: &mut Gate, visit: &mut impl FnMut(&mut usize) -> Option<()>) -> Option<()> {
    match gate {
        Gate::Cx { control, target } | Gate::Cz { control, target } => {
            visit(control)?;
            visit(target)
        }
        Gate::U2 { targets, .. } => targets.iter_mut().try_for_each(visit),
        Gate::H { target }
        | Gate::X { target }
        | Gate::Y { target }
        | Gate::Z { target }
        | Gate::S { target }
        | Gate::T { target }
        | Gate::Rx { target, .. }
        | Gate::Ry { target, .. }
        | Gate::Rz { target, .. }
        | Gate::U { target, .. } => visit(target),
    }
}
