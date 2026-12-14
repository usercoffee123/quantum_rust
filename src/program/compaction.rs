use super::{InitialState, Instruction, Program};
use crate::Gate;

impl Program {
    /// Keep only the wires referenced by an ideal terminal measurement program.
    pub(super) fn compact_terminal(&self) -> Option<Self> {
        if self.num_qubits >= usize::BITS as usize
            || self.shots.is_none()
            || !self.results.is_empty()
            || !self.estimates.is_empty()
        {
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
                    add_wire(&mut active, self.num_qubits, gate.target())?;
                    if let Gate::Cx { control, .. } | Gate::Cz { control, .. } = *gate {
                        add_wire(&mut active, self.num_qubits, control)?;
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
        for instruction in &mut compact.instructions {
            match instruction {
                Instruction::Gate { gate } => match gate {
                    Gate::Cx { control, target } | Gate::Cz { control, target } => {
                        *control = remap(*control);
                        *target = remap(*target);
                    }
                    Gate::H { target }
                    | Gate::X { target }
                    | Gate::Y { target }
                    | Gate::Z { target }
                    | Gate::S { target }
                    | Gate::T { target }
                    | Gate::Rx { target, .. }
                    | Gate::Ry { target, .. }
                    | Gate::Rz { target, .. }
                    | Gate::U { target, .. } => *target = remap(*target),
                },
                Instruction::Measure { qubit, .. } => *qubit = remap(*qubit),
                _ => unreachable!("compaction requires a gate and measurement program"),
            }
        }
        for error in &mut compact.readout_errors {
            error.qubit = remap(error.qubit);
        }
        for group in &mut compact.correlated_readout {
            group.qubits = group.qubits.map(remap);
        }
        Some(compact)
    }
}

fn add_wire(active: &mut usize, width: usize, wire: usize) -> Option<()> {
    if wire >= width {
        return None;
    }
    *active |= 1 << wire;
    Some(())
}
